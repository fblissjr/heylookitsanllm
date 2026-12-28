"""Unit, boundary, and Metal numerical parity tests for native Mistral 5 (NemoChonk).

Covers:
- Core parser/template/discovery plumbing (CPU-only): ``[THINK]``/``[/THINK]``
  streaming parser, ``MISTRAL5_CHAT_TEMPLATE`` + ``thinking_controls``,
  ``[TOOL_CALLS]``/``[ARGS]`` preservation, ``params.json`` + ``tekken.json``
  modality/importer/context-length discovery, and multi-Mac ``mlx_pipeline``
  sublayer-slot filtering.
- Reusable ``_primitives/`` numerical & kernel parity (Metal): ``gdp.py``
  (inverse kernel + prefill/decode equivalence + ``omlx#6605`` conv buffer
  contiguity), ``sparse_attention.py`` (dense->sparse cutoff, verify parity,
  ``QuantizedKVCache``), ``mxfp4.py`` (sorted kernel, FP32 logits kernel,
  4-way partitioned reduction), and ``vision_pixtral.py``.
- End-to-end native ``load_model_and_processor`` + ``load_drafter`` from a
  synthetic multi-shard consolidated Mistral 5 snapshot (shard-selective MTP
  load, Tekken v15 image grid expansion, hybrid cache rollback exactness, and
  bundled MTP draft/verify loop).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image


def _require_metal():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Requires Metal GPU")
    return mx


def _minimal_tekken_payload() -> dict[str, Any]:
    """Minimal Tekken v15 JSON accepted by transformers' MistralConverter."""
    named = {
        0: "<unk>",
        1: "<s>",
        2: "</s>",
        3: "[INST]",
        4: "[/INST]",
        5: "[AVAILABLE_TOOLS]",
        6: "[/AVAILABLE_TOOLS]",
        7: "[TOOL_RESULTS]",
        8: "[/TOOL_RESULTS]",
        9: "[TOOL_CALLS]",
        10: "[IMG]",
        11: "<pad>",
        12: "[IMG_BREAK]",
        13: "[IMG_END]",
        17: "[SYSTEM_PROMPT]",
        18: "[/SYSTEM_PROMPT]",
        19: "[ARGS]",
        34: "[THINK]",
        35: "[/THINK]",
        36: "[MODEL_SETTINGS]",
        37: "[/MODEL_SETTINGS]",
    }
    specials = [
        {"rank": r, "token_str": named.get(r, f"<SPECIAL_{r}>"), "is_control": True}
        for r in range(38)
    ]
    # 256 byte tokens + a few ASCII words (ranks 0..259 -> IDs 1000..1259)
    vocab = [
        {
            "rank": i,
            "token_bytes": base64.b64encode(bytes([i])).decode("ascii"),
            "token_str": None,
        }
        for i in range(256)
    ]
    return {
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "num_vocab_tokens": 1256,
            "default_vocab_size": 1256,
            "default_num_special_tokens": 1000,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
        "image": {
            "image_patch_size": 16,
            "max_image_size": 64,
            "spatial_merge_size": 2,
        },
    }


def _tiny_mistral5_params(
    *,
    include_vision: bool = True,
    include_mtp: bool = True,
    router_bias_space: str = "score",
    expert_hidden_dim: int = 64,
) -> dict[str, Any]:
    params: dict[str, Any] = {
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
            "expert_hidden_dim": expert_hidden_dim,
            "routed_scale": 1.0,
            "router_bias_space": router_bias_space,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
    }
    if include_vision:
        params["vision_encoder"] = {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "patch_size": 16,
            "image_size": 64,
            "num_channels": 3,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "spatial_merge_size": 2,
            "image_token_id": 10,
        }
    if include_mtp:
        params["mtp"] = {
            "n_layers": 1,
            "depth": 3,
            "shortcut_moe": False,
            "dsa": {
                "topk": 6,
                "n_heads": 2,
                "head_dim": 32,
                "norm_eps": 1e-6,
                "fp8_indexer": False,
                "fp8_kv_cache": False,
            },
        }
    return params


# ---------------------------------------------------------------------------
# 1. CPU-only parser, template, discovery, registry & pipeline tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_mistral5_thinking_parser_bracket_tags_streaming() -> None:
    from heylook_llm.thinking_parser import StreamingThinkingParser

    parser = StreamingThinkingParser(open_tag="[THINK]", close_tag="[/THINK]")
    stream = ["[", "TH", "INK]", "let me ", "think", "[/", "THI", "NK]", "Final answer."]
    thinking_parts: list[str] = []
    text_parts: list[str] = []
    for chunk in stream:
        for kind, text in parser.process_chunk(chunk):
            if kind == "thinking":
                thinking_parts.append(text)
            else:
                text_parts.append(text)
    for kind, text in parser.flush():
        if kind == "thinking":
            thinking_parts.append(text)
        else:
            text_parts.append(text)

    assert "".join(thinking_parts) == "let me think"
    assert "".join(text_parts) == "Final answer."

    single = StreamingThinkingParser(open_tag="[THINK]", close_tag="[/THINK]")
    s_chunks = single.process_chunk("[THINK]step 1[/THINK]42") + single.flush()
    assert "".join(t for k, t in s_chunks if k == "thinking") == "step 1"
    assert "".join(t for k, t in s_chunks if k != "thinking") == "42"


@pytest.mark.unit
def test_mistral5_template_info_controls_and_tool_preserve(tmp_path: Path) -> None:
    from heylook_llm.models.mistral5.template import MISTRAL5_CHAT_TEMPLATE
    from heylook_llm.providers.common.template_info import (
        read_template_info,
        thinking_budget_markers,
    )
    from heylook_llm.providers.common.vlm_inputs import thinking_for_template
    from heylook_llm.thinking_controls import detect as detect_thinking_controls
    from heylook_llm.tool_calling import tool_preserve_tokens

    (tmp_path / "params.json").write_text(
        json.dumps(_tiny_mistral5_params()), encoding="utf-8"
    )
    (tmp_path / "tekken.json").write_text(
        json.dumps(_minimal_tekken_payload()), encoding="utf-8"
    )

    info = read_template_info(tmp_path, "auto")
    assert info.template_source == "mistral5_tekken"
    assert info.has_thinking_markers is True
    assert info.thinking_open_tag == "[THINK]"
    assert info.thinking_close_tag == "[/THINK]"
    assert "</s>" in info.special_tokens
    assert "[THINK]" in info.special_tokens
    assert "[/THINK]" in info.special_tokens
    assert thinking_budget_markers(info) == ("[THINK]", "[/THINK]")

    # Multi-turn assistant thinking reconstruction uses [THINK]...[/THINK] cleanly.
    reconstructed = thinking_for_template(
        {"role": "assistant", "content": "Answer", "thinking": "Plan"}, info
    )
    assert "thinking" not in reconstructed
    assert reconstructed["content"] == "[THINK]Plan[/THINK]Answer"

    # Zero-hardcoding template probe finds low/high/max effort levels.
    controls = detect_thinking_controls(MISTRAL5_CHAT_TEMPLATE)
    assert controls is not None
    assert controls["depth"] is not None
    assert controls["depth"]["variable"] == "reasoning_effort"
    assert set(controls["depth"]["values"]) == {"low", "high", "max"}
    assert controls["depth"]["default"] == "high"
    assert controls["depth"]["unknown"] == "raises"

    # Mistral tool parser preserves both [TOOL_CALLS] and [ARGS].
    preserved = tool_preserve_tokens("mistral")
    assert "[TOOL_CALLS]" in preserved
    assert "[ARGS]" in preserved


@pytest.mark.unit
def test_mistral5_discovery_modalities_registry_and_context_length(tmp_path: Path) -> None:
    from heylook_llm.modality_detect import (
        detect_modalities,
        is_mistral5_params,
        read_model_config_json,
    )
    from heylook_llm.model_importer import ModelImporter
    from heylook_llm.models.registry import (
        canonical_native_model_type,
        has_bundled_native_mtp,
        resolve_loader_backend,
    )
    from heylook_llm.providers.common.loader_routing import (
        mlx_drafter_kind,
        mlx_vlm_supports,
    )
    from heylook_llm.providers.mlx_describe import _config_json_context_length

    vlm_dir = tmp_path / "NemoChonk-Flash"
    vlm_dir.mkdir()
    raw_params = _tiny_mistral5_params(include_vision=True)
    assert is_mistral5_params(raw_params)
    (vlm_dir / "params.json").write_text(json.dumps(raw_params), encoding="utf-8")
    (vlm_dir / "tekken.json").write_text(
        json.dumps(_minimal_tekken_payload()), encoding="utf-8"
    )
    (vlm_dir / "consolidated-00001-of-00002.safetensors").write_bytes(b"stub")
    (vlm_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "tok_embeddings.weight": "consolidated-00001-of-00002.safetensors",
                    "mtp_linear.weight": "consolidated-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    parsed = read_model_config_json(vlm_dir)
    assert parsed is not None
    assert parsed["model_type"] == "mistral5"
    assert detect_modalities(vlm_dir) == ["text", "vision"]
    assert ModelImporter()._is_mlx_model(vlm_dir) is True
    assert resolve_loader_backend(vlm_dir) == ("native", "mistral5")
    assert has_bundled_native_mtp(vlm_dir) is True
    assert mlx_vlm_supports("mistral5") is True
    assert mlx_drafter_kind({"model_type": "mistral5_mtp"}) == "mtp"
    assert canonical_native_model_type("nemochonk") == "mistral5"
    assert canonical_native_model_type("mistral_large5") == "mistral5"
    _config_json_context_length.cache_clear()
    assert _config_json_context_length(str(vlm_dir)) == 1048576

    # Text-only params.json (no vision_encoder) resolves as mistral5_text.
    txt_dir = tmp_path / "NemoChonk-Text"
    txt_dir.mkdir()
    (txt_dir / "params.json").write_text(
        json.dumps(_tiny_mistral5_params(include_vision=False)), encoding="utf-8"
    )
    assert detect_modalities(txt_dir) == ["text"]
    assert resolve_loader_backend(txt_dir) == ("native", "mistral5_text")


@pytest.mark.unit
def test_mistral5_pipeline_sublayer_slot_sharding(tmp_path: Path) -> None:
    from heylook_llm.providers.common.mlx_pipeline import (
        PipelineAssignment,
        _raw_mistral5_slot_to_block_map,
        filter_safetensors_for_rank,
        read_total_layers_from_config,
        should_keep_weight_key,
    )

    # hybrid_layer_pattern = "M-ME*E" -> 6 raw slots -> 3 logical decoder blocks:
    #   block 0: slots 0, 1 (M-)
    #   block 1: slots 2, 3 (ME)
    #   block 2: slots 4, 5 (*E)
    (tmp_path / "params.json").write_text(
        json.dumps(_tiny_mistral5_params()), encoding="utf-8"
    )
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "tok_embeddings.weight": "consolidated-00001-of-00003.safetensors",
                    "vision_encoder.ln_pre.weight": "consolidated-00001-of-00003.safetensors",
                    "layers.0.attention.wq.weight": "consolidated-00001-of-00003.safetensors",
                    "layers.1.ffn.ffn.w1.weight": "consolidated-00001-of-00003.safetensors",
                    "layers.2.experts.0.w1.weight": "consolidated-00002-of-00003.safetensors",
                    "layers.4.attention.wq.weight": "consolidated-00003-of-00003.safetensors",
                    "layers.5.shared_experts.w1.weight": "consolidated-00003-of-00003.safetensors",
                    "output.weight": "consolidated-00003-of-00003.safetensors",
                    "mtp_linear.weight": "consolidated-00003-of-00003.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    assert read_total_layers_from_config(tmp_path) == 3
    slot_map = _raw_mistral5_slot_to_block_map(tmp_path)
    assert slot_map == {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2}

    rank0 = PipelineAssignment(rank=0, world_size=2, start_layer=0, end_layer=2, total_layers=3)
    rank1 = PipelineAssignment(rank=1, world_size=2, start_layer=2, end_layer=3, total_layers=3)

    assert should_keep_weight_key("layers.2.experts.0.w1.weight", rank0, raw_slot_to_block=slot_map)
    assert not should_keep_weight_key("layers.2.experts.0.w1.weight", rank1, raw_slot_to_block=slot_map)
    assert should_keep_weight_key("layers.4.attention.wq.weight", rank1, raw_slot_to_block=slot_map)
    assert should_keep_weight_key("layers.5.shared_experts.w1.weight", rank1, raw_slot_to_block=slot_map)
    assert not should_keep_weight_key("tok_embeddings.weight", rank1, raw_slot_to_block=slot_map)
    assert not should_keep_weight_key("mtp_linear.weight", rank1, raw_slot_to_block=slot_map)

    rank1_shards = [p.name for p in filter_safetensors_for_rank(tmp_path, rank1)]
    assert rank1_shards == ["consolidated-00003-of-00003.safetensors"]


# ---------------------------------------------------------------------------
# 2. Metal primitive & kernel numerical parity tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_gdp_inverse_kernel_and_prefill_vs_decode_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = _require_metal()
    from heylook_llm.models._primitives.caches import ArraysCache
    from heylook_llm.models._primitives.gdp import (
        GatedDeltaProduct,
        _portable_inverse,
        unit_lower_inverse,
    )
    from heylook_llm.models._primitives.mxfp4 import ShortBlockExactLinear

    mx.random.seed(42)
    # 1. Verify Metal inverse kernel matches portable inverse for both
    #    direct (heads=24, Nano) and blocked (heads=40, Flash) paths.
    for heads in (24, 40):
        raw = mx.random.normal((1, heads, 64, 64), dtype=mx.float32) * 0.05
        tril_mask = mx.arange(64)[:, None] > mx.arange(64)[None, :]
        lower = mx.where(tril_mask, raw, 0.0)
        monkeypatch.setenv("HEYLOOK_GDP_INVERSE_KERNEL", "1")
        gpu_inv = unit_lower_inverse(lower)
        monkeypatch.setenv("HEYLOOK_GDP_INVERSE_KERNEL", "0")
        ref_inv = _portable_inverse(lower)
        mx.eval(gpu_inv, ref_inv)
        diff = float(mx.max(mx.abs(gpu_inv - ref_inv)).item())
        assert diff < 1e-4, f"GDP inverse kernel mismatch for heads={heads}: {diff}"

    monkeypatch.setenv("HEYLOOK_GDP_INVERSE_KERNEL", "1")

    # 2. Verify grouped prefill (n=25 -> 75 > 64 tile boundary!) matches
    #    token-by-token recurrence and stores compact conv tail (omlx#6605).
    gdp = GatedDeltaProduct(
        hidden_size=64,
        n_qk_heads=2,
        qk_head_dim=32,
        v_head_dim=32,
        num_householder=3,
        conv_kernel_size=4,
        decay_lower_bound=-10.0,
        rms_norm_eps=1e-5,
        linear_cls=ShortBlockExactLinear,
    )
    gdp.eval()
    x = mx.random.normal((1, 25, 64), dtype=mx.float32).astype(mx.bfloat16)

    cache_prefill = ArraysCache(2)
    y_prefill = gdp(x, cache_prefill)
    mx.eval(y_prefill, cache_prefill[0], cache_prefill[1])

    cache_step = ArraysCache(2)
    ys = []
    for t in range(25):
        ys.append(gdp(x[:, t : t + 1], cache_step))
    y_step = mx.concatenate(ys, axis=1)
    mx.eval(y_step, cache_step[0], cache_step[1])

    # Conv history must be compact (width - 1 = 3 steps), not a view over 25 steps.
    assert tuple(cache_prefill[0].shape) == (1, 3, gdp.conv.weight.shape[0])
    assert cache_prefill[0].nbytes == cache_prefill[0].size * cache_prefill[0].dtype.size

    max_y_diff = float(mx.max(mx.abs(y_prefill.astype(mx.float32) - y_step.astype(mx.float32))).item())
    max_s_diff = float(mx.max(mx.abs(cache_prefill[1] - cache_step[1])).item())
    assert max_y_diff < 2e-2, f"GDP prefill vs step output diff {max_y_diff}"
    assert max_s_diff < 2e-2, f"GDP prefill vs step state diff {max_s_diff}"


@pytest.mark.unit
def test_sparse_mqa_verify_parity_and_quantized_kv_cache() -> None:
    mx = _require_metal()
    from heylook_llm.models._primitives.caches import KVCache, QuantizedKVCache
    from heylook_llm.models._primitives.mxfp4 import ShortBlockExactLinear
    from heylook_llm.models._primitives.sparse_attention import SparseMQAAttention

    mx.random.seed(7)
    attn = SparseMQAAttention(
        hidden_size=64,
        num_attention_heads=4,
        head_dim=32,
        dsa={
            "topk": 6,
            "n_heads": 2,
            "head_dim": 32,
            "norm_eps": 1e-6,
            "fp8_indexer": False,
            "fp8_kv_cache": False,
        },
        linear_cls=ShortBlockExactLinear,
    )
    attn.set_dtype(mx.bfloat16)
    attn.eval()

    prompt = mx.random.normal((1, 4, 64), dtype=mx.float32).astype(mx.bfloat16)
    block = mx.random.normal((1, 4, 64), dtype=mx.float32).astype(mx.bfloat16)

    # Crosses topk=6 cutoff mid-block (lengths 5, 6, 7, 8)!
    c_block = KVCache()
    _ = attn(prompt, c_block)
    y_block = attn(block, c_block)
    mx.eval(y_block)

    c_step = KVCache()
    _ = attn(prompt, c_step)
    y_steps = mx.concatenate([attn(block[:, i : i + 1], c_step) for i in range(4)], axis=1)
    mx.eval(y_steps)

    diff = float(mx.max(mx.abs(y_block.astype(mx.float32) - y_steps.astype(mx.float32))).item())
    assert diff == 0.0, f"SparseMQAAttention verify block != step decode: {diff}"

    # QuantizedKVCache compatibility (dim + index_dim = 64, divisible by group_size=64).
    qcache = QuantizedKVCache(group_size=32, bits=8)
    yq = attn(prompt, qcache)
    yq2 = attn(block[:, :1], qcache)
    mx.eval(yq, yq2)
    assert yq2.shape == (1, 1, 64)


@pytest.mark.unit
def test_mxfp4_sorted_kernel_partitioned_reduce_and_fp32_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mx = _require_metal()
    from heylook_llm.models._primitives.moe import _gather_sort
    from heylook_llm.models._primitives.mxfp4 import (
        FP32OutputProjection,
        MXFP4ExpertLinear,
        PartitionedMXFP4Down,
        reduce_expert_partitions,
    )

    mx.random.seed(11)

    # 1. MXFP4 sorted Metal kernel vs gather_qmm fallback
    lin = MXFP4ExpertLinear(
        128, 64, num_experts=8, bias=False, group_size=32, bits=4, mode="mxfp4"
    )
    x = mx.random.normal((1, 16, 1, 1, 128), dtype=mx.float32).astype(mx.bfloat16)
    indices = mx.random.randint(0, 8, (1, 16, 4), dtype=mx.uint32)
    sx, sind, order = _gather_sort(x, indices)
    monkeypatch.setenv("HEYLOOK_MXFP4_SORTED_KERNEL", "1")
    out_kernel = lin(sx, sind, sorted_indices=True)
    monkeypatch.setenv("HEYLOOK_MXFP4_SORTED_KERNEL", "0")
    out_ref = lin(sx, sind, sorted_indices=True)
    mx.eval(out_kernel, out_ref)
    assert float(mx.max(mx.abs(out_kernel.astype(mx.float32) - out_ref.astype(mx.float32))).item()) < 1e-2

    # 2. Flash 4-way PartitionedMXFP4Down + reduce_expert_partitions kernel vs fallback
    pdown = PartitionedMXFP4Down(
        256, 128, parts=4, num_experts=8, bias=False, group_size=32, bits=4, mode="mxfp4"
    )
    hx = mx.random.normal((1, 16, 1, 1, 256), dtype=mx.float32).astype(mx.bfloat16)
    shx, sind2, order2 = _gather_sort(hx, indices)
    weights = mx.softmax(mx.random.normal((1, 16, 4), dtype=mx.float32), axis=-1)
    monkeypatch.setenv("HEYLOOK_MXFP4_SORTED_KERNEL", "1")
    partials = pdown.partials(shx, sind2, sorted_indices=True)
    monkeypatch.setenv("HEYLOOK_EXPERT_PARTITION_REDUCE_KERNEL", "1")
    red_k = reduce_expert_partitions(partials, weights, order2)
    monkeypatch.setenv("HEYLOOK_EXPERT_PARTITION_REDUCE_KERNEL", "0")
    red_ref = reduce_expert_partitions(partials, weights, order2)
    mx.eval(red_k, red_ref)
    assert float(mx.max(mx.abs(red_k.astype(mx.float32) - red_ref.astype(mx.float32))).item()) == 0.0

    # 3. FP32OutputProjection kernel vs fallback & row invariance (T=1 vs T=4)
    head = FP32OutputProjection(128, 64, bias=False)
    head.weight = head.weight.astype(mx.bfloat16)
    h = mx.random.normal((1, 4, 128), dtype=mx.float32).astype(mx.bfloat16)
    monkeypatch.setenv("HEYLOOK_BF16_FP32_LOGITS_KERNEL", "1")
    lg_k = head(h)
    lg_rows = mx.concatenate([head(h[:, i : i + 1]) for i in range(4)], axis=1)
    monkeypatch.setenv("HEYLOOK_BF16_FP32_LOGITS_KERNEL", "0")
    lg_ref = head(h)
    mx.eval(lg_k, lg_rows, lg_ref)
    assert lg_k.dtype == mx.float32
    assert float(mx.max(mx.abs(lg_k - lg_rows)).item()) == 0.0
    assert float(mx.max(mx.abs(lg_k - lg_ref)).item()) < 1e-4


    # 4. Direct fc2_parts=4 packing matches two-step pack + partition_mxfp4_experts bit-for-bit
    from heylook_llm.models._primitives.mxfp4 import (
        pack_mxfp4_experts,
        partition_mxfp4_experts,
    )

    raw_a: dict[str, Any] = {}
    raw_b: dict[str, Any] = {}
    for ei in range(4):
        wq1, ws1 = mx.quantize(
            mx.random.normal((64, 64), dtype=mx.float32).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        wq2, ws2 = mx.quantize(
            mx.random.normal((64, 256), dtype=mx.float32).astype(mx.bfloat16),
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        for target in (raw_a, raw_b):
            target[f"layers.0.experts.{ei}.w1.weight"] = wq1.view(mx.uint8)
            target[f"layers.0.experts.{ei}.w1.weight_scale"] = ws1
            target[f"layers.0.experts.{ei}.w2.weight"] = wq2.view(mx.uint8)
            target[f"layers.0.experts.{ei}.w2.weight_scale"] = ws2
    out_direct: dict[str, Any] = {}
    out_twostep: dict[str, Any] = {}
    pack_mxfp4_experts(raw_a, "layers.0.", "dst.", 4, out_direct, fc2_parts=4)
    pack_mxfp4_experts(raw_b, "layers.0.", "dst.", 4, out_twostep, fc2_parts=1)
    partition_mxfp4_experts(out_twostep, 4, 4)
    for k in out_direct:
        mx.eval(out_direct[k], out_twostep[k])
        assert mx.array_equal(out_direct[k], out_twostep[k]).item(), f"Mismatch on {k}"


# ---------------------------------------------------------------------------
# 3. End-to-end synthetic consolidated snapshot + MTP speculative decode
# ---------------------------------------------------------------------------


def _build_synthetic_consolidated_snapshot(
    root: Path,
    params: dict[str, Any],
) -> None:
    """Write a complete raw consolidated Mistral 5 checkpoint (2 shards: trunk + MTP)."""
    import mlx.core as mx
    from heylook_llm.models.mistral5 import (
        Mistral5MTPConfig,
        Mistral5MTPDraftModel,
        Mistral5ModelConfig,
        Mistral5ModelWrapper,
    )

    root.mkdir(parents=True, exist_ok=True)
    (root / "params.json").write_text(json.dumps(params), encoding="utf-8")
    (root / "tekken.json").write_text(
        json.dumps(_minimal_tekken_payload()), encoding="utf-8"
    )

    mx.random.seed(123)
    cfg = Mistral5ModelConfig.from_dict(params)
    model = Mistral5ModelWrapper(cfg)
    text = cfg.text_config
    d = text.hidden_size
    moe = text.moe
    num_experts = int(moe["num_experts"])
    latent = int(moe["expert_latent_dim"])
    eh = int(moe["expert_hidden_dim"])

    def _bf16(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        return (mx.random.normal(shape, dtype=mx.float32) * scale).astype(mx.bfloat16)

    def _mxfp4_pair(out_dim: int, in_dim: int) -> tuple[mx.array, mx.array]:
        w_f = _bf16((out_dim, in_dim), scale=0.1)
        wq, scales = mx.quantize(w_f, group_size=32, bits=4, mode="mxfp4")
        return wq.view(mx.uint8), scales

    trunk: dict[str, mx.array] = {
        "tok_embeddings.weight": _bf16((text.vocab_size, d)),
        "wide_residual_readout.read_logit": mx.zeros((text.num_residuals,), dtype=mx.float32),
        "norm.weight": mx.ones((d,), dtype=mx.bfloat16),
        "output.weight": _bf16((text.vocab_size, d)),
    }

    # Vision encoder + projector raw weights
    vc = cfg.vision_config
    assert vc is not None
    trunk["vision_encoder.patch_conv.weight"] = _bf16(
        (vc.hidden_size, vc.num_channels, vc.patch_size, vc.patch_size)
    )
    trunk["vision_encoder.ln_pre.weight"] = mx.ones((vc.hidden_size,), dtype=mx.bfloat16)
    for li in range(vc.num_hidden_layers):
        vp = f"vision_encoder.transformer.layers.{li}"
        trunk[f"{vp}.attention_norm.weight"] = mx.ones((vc.hidden_size,), dtype=mx.bfloat16)
        trunk[f"{vp}.ffn_norm.weight"] = mx.ones((vc.hidden_size,), dtype=mx.bfloat16)
        for p in ("wq", "wk", "wv", "wo"):
            trunk[f"{vp}.attention.{p}.weight"] = _bf16((vc.hidden_size, vc.hidden_size))
        trunk[f"{vp}.feed_forward.w1.weight"] = _bf16((vc.intermediate_size, vc.hidden_size))
        trunk[f"{vp}.feed_forward.w3.weight"] = _bf16((vc.intermediate_size, vc.hidden_size))
        trunk[f"{vp}.feed_forward.w2.weight"] = _bf16((vc.hidden_size, vc.intermediate_size))
    trunk["pre_mm_projector_norm.weight"] = mx.ones((vc.hidden_size,), dtype=mx.bfloat16)
    trunk["patch_merger.merging_layer.weight"] = _bf16(
        (vc.hidden_size, vc.hidden_size * (cfg.spatial_merge_size**2))
    )
    trunk["vision_language_adapter.w_in.weight"] = _bf16((d, vc.hidden_size))
    trunk["vision_language_adapter.w_out.weight"] = _bf16((d, d))

    # Decoder raw per-sublayer slots
    gdp = text.gdp
    h_gdp, dk, dv, r, kw = (
        gdp["n_qk_heads"],
        gdp["qk_head_dim"],
        gdp["v_head_dim"],
        gdp["num_householder"],
        gdp["conv_kernel_size"],
    )
    for slot, mixer, ffn in text.blocks:
        ap = f"layers.{slot}"
        trunk[f"{ap}.attention_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        trunk[f"{ap}.attention_connection.reader.read_logit"] = mx.zeros((text.num_residuals,))
        trunk[f"{ap}.attention_connection.writer.write_logit"] = mx.zeros((text.num_residuals,))
        trunk[f"{ap}.attention_connection.writer.discount.retention_logit"] = mx.zeros(
            (text.num_residuals,)
        )
        if mixer == "M":
            q_sz = h_gdp * dk
            k_sz = q_sz * r
            v_sz = h_gdp * dv * r
            trunk[f"{ap}.attention.wq.weight"] = _bf16((q_sz, d))
            trunk[f"{ap}.attention.wk.weight"] = _bf16((k_sz, d))
            trunk[f"{ap}.attention.wv.weight"] = _bf16((v_sz, d))
            trunk[f"{ap}.attention.q_conv1d.weight"] = _bf16((q_sz, kw))
            trunk[f"{ap}.attention.k_conv1d.weight"] = _bf16((k_sz, kw))
            trunk[f"{ap}.attention.v_conv1d.weight"] = _bf16((v_sz, kw))
            trunk[f"{ap}.attention.wo_gate.weight"] = _bf16((h_gdp * dv, d))
            trunk[f"{ap}.attention.w_decay.weight"] = _bf16((h_gdp, d))
            trunk[f"{ap}.attention.w_beta.weight"] = _bf16((h_gdp * r, d))
            trunk[f"{ap}.attention.decay.A_log"] = mx.zeros((h_gdp,), dtype=mx.float32)
            trunk[f"{ap}.attention.decay.dt_bias"] = mx.zeros((h_gdp,), dtype=mx.float32)
            trunk[f"{ap}.attention.o_norm.weight"] = mx.ones((h_gdp * dv,), dtype=mx.bfloat16)
            trunk[f"{ap}.attention.wo.weight"] = _bf16((d, h_gdp * dv))
        else:
            dsa = text.dsa
            trunk[f"{ap}.attention.wq.weight"] = _bf16(
                (text.num_attention_heads * text.head_dim, d)
            )
            trunk[f"{ap}.attention.wk.weight"] = _bf16((text.head_dim, d))
            trunk[f"{ap}.attention.wv.weight"] = _bf16((text.head_dim, d))
            trunk[f"{ap}.attention.wo.weight"] = _bf16(
                (d, text.num_attention_heads * text.head_dim)
            )
            trunk[f"{ap}.attention.indexer.q_input_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
            trunk[f"{ap}.attention.indexer.q_input_norm.bias"] = mx.zeros((d,), dtype=mx.bfloat16)
            trunk[f"{ap}.attention.indexer.wq_b.weight"] = _bf16(
                (dsa["n_heads"] * dsa["head_dim"], d)
            )
            trunk[f"{ap}.attention.indexer.wk.weight"] = _bf16((dsa["head_dim"], d))
            trunk[f"{ap}.attention.indexer.k_norm.weight"] = mx.ones(
                (dsa["head_dim"],), dtype=mx.bfloat16
            )
            trunk[f"{ap}.attention.indexer.k_norm.bias"] = mx.zeros(
                (dsa["head_dim"],), dtype=mx.bfloat16
            )
            trunk[f"{ap}.attention.indexer.weights_proj.weight"] = _bf16((dsa["n_heads"], d))

        if ffn:
            fp = f"layers.{slot + 1}"
            trunk[f"{fp}.ffn_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
            trunk[f"{fp}.ffn_connection.reader.read_logit"] = mx.zeros((text.num_residuals,))
            trunk[f"{fp}.ffn_connection.writer.write_logit"] = mx.zeros((text.num_residuals,))
            trunk[f"{fp}.ffn_connection.writer.discount.retention_logit"] = mx.zeros(
                (text.num_residuals,)
            )
            if ffn == "-":
                trunk[f"{fp}.ffn.ffn.w1.weight"] = _bf16((text.intermediate_size, d))
                trunk[f"{fp}.ffn.ffn.w2.weight"] = _bf16((d, text.intermediate_size))
            else:
                # Routed experts live on the preceding mixer slot (ap = layers.{slot}).
                trunk[f"{fp}.shortcut_moe_reader.read_logit"] = mx.zeros((text.num_residuals,))
                trunk[f"{fp}.shortcut_moe_pre_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
                trunk[f"{fp}.gate.weight"] = _bf16((num_experts, d))
                trunk[f"{fp}.router_biases"] = mx.zeros((num_experts,), dtype=mx.float32)
                trunk[f"{fp}.routed_expert_down_proj.weight"] = _bf16((latent, d))
                trunk[f"{fp}.routed_expert_norm.weight"] = mx.ones((latent,), dtype=mx.bfloat16)
                trunk[f"{fp}.routed_expert_up_proj.weight"] = _bf16((d, latent))
                trunk[f"{fp}.shared_experts.w1.weight"] = _bf16((eh, d))
                trunk[f"{fp}.shared_experts.w2.weight"] = _bf16((d, eh))
                for ei in range(num_experts):
                    w1q, w1s = _mxfp4_pair(eh, latent)
                    w2q, w2s = _mxfp4_pair(latent, eh)
                    trunk[f"{ap}.experts.{ei}.w1.weight"] = w1q
                    trunk[f"{ap}.experts.{ei}.w1.weight_scale"] = w1s
                    trunk[f"{ap}.experts.{ei}.w2.weight"] = w2q
                    trunk[f"{ap}.experts.{ei}.w2.weight_scale"] = w2s

    # Bundled MTP weights in shard 2
    mtp_shard: dict[str, mx.array] = {}
    if params.get("mtp"):
        mtp_dsa = params["mtp"]["dsa"]
        mtp_shard["mtp_norm_e.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        mtp_shard["mtp_norm_h.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        mtp_shard["mtp_linear.weight"] = _bf16((d, 2 * d))
        mtp_shard["mtp_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        mp = "mtp_layers.0"
        mtp_shard[f"{mp}.attention_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        mtp_shard[f"{mp}.ffn_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        mtp_shard[f"{mp}.attention.wq.weight"] = _bf16(
            (text.num_attention_heads * text.head_dim, d)
        )
        mtp_shard[f"{mp}.attention.wk.weight"] = _bf16((text.head_dim, d))
        mtp_shard[f"{mp}.attention.wv.weight"] = _bf16((text.head_dim, d))
        mtp_shard[f"{mp}.attention.wo.weight"] = _bf16(
            (d, text.num_attention_heads * text.head_dim)
        )
        mtp_shard[f"{mp}.attention.indexer.q_input_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        mtp_shard[f"{mp}.attention.indexer.q_input_norm.bias"] = mx.zeros((d,), dtype=mx.bfloat16)
        mtp_shard[f"{mp}.attention.indexer.wq_b.weight"] = _bf16(
            (mtp_dsa["n_heads"] * mtp_dsa["head_dim"], d)
        )
        mtp_shard[f"{mp}.attention.indexer.wk.weight"] = _bf16((mtp_dsa["head_dim"], d))
        mtp_shard[f"{mp}.attention.indexer.k_norm.weight"] = mx.ones(
            (mtp_dsa["head_dim"],), dtype=mx.bfloat16
        )
        mtp_shard[f"{mp}.attention.indexer.k_norm.bias"] = mx.zeros(
            (mtp_dsa["head_dim"],), dtype=mx.bfloat16
        )
        mtp_shard[f"{mp}.attention.indexer.weights_proj.weight"] = _bf16((mtp_dsa["n_heads"], d))
        mtp_shard[f"{mp}.gate.weight"] = _bf16((num_experts, d))
        mtp_shard[f"{mp}.router_biases"] = mx.zeros((num_experts,), dtype=mx.float32)
        mtp_shard[f"{mp}.routed_expert_down_proj.weight"] = _bf16((latent, d))
        mtp_shard[f"{mp}.routed_expert_norm.weight"] = mx.ones((latent,), dtype=mx.bfloat16)
        mtp_shard[f"{mp}.routed_expert_up_proj.weight"] = _bf16((d, latent))
        mtp_shard[f"{mp}.shared_experts.w1.weight"] = _bf16((eh, d))
        mtp_shard[f"{mp}.shared_experts.w2.weight"] = _bf16((d, eh))
        for ei in range(num_experts):
            w1q, w1s = _mxfp4_pair(eh, latent)
            w2q, w2s = _mxfp4_pair(latent, eh)
            mtp_shard[f"{mp}.experts.{ei}.w1.weight"] = w1q
            mtp_shard[f"{mp}.experts.{ei}.w1.weight_scale"] = w1s
            mtp_shard[f"{mp}.experts.{ei}.w2.weight"] = w2q
            mtp_shard[f"{mp}.experts.{ei}.w2.weight_scale"] = w2s

    shard1_name = "consolidated-00001-of-00002.safetensors"
    shard2_name = "consolidated-00002-of-00002.safetensors"
    mx.save_safetensors(str(root / shard1_name), trunk)
    mx.save_safetensors(str(root / shard2_name), mtp_shard)

    weight_map = {k: shard1_name for k in trunk}
    weight_map.update({k: shard2_name for k in mtp_shard})
    (root / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    del model, Mistral5MTPConfig, Mistral5MTPDraftModel


@pytest.mark.unit
def test_mistral5_end_to_end_load_vision_prefix_cache_and_mtp_rollback(
    tmp_path: Path,
) -> None:
    mx = _require_metal()
    from heylook_llm.models._primitives.caches import ArraysCache, KVCache
    from heylook_llm.models.registry import (
        load_drafter,
        load_model_and_processor,
        validate_drafter_compatibility,
    )

    snap = tmp_path / "mistral5_nano_snapshot"
    _build_synthetic_consolidated_snapshot(
        snap, _tiny_mistral5_params(router_bias_space="score", expert_hidden_dim=64)
    )

    model, processor = load_model_and_processor(snap)
    assert getattr(model, "_heylook_native_model", False) is True
    assert getattr(model, "_heylook_native_model_type", None) == "mistral5"
    assert hasattr(processor, "detokenizer")
    assert hasattr(processor.tokenizer, "stopping_criteria")

    # 1. Tekken v15 template + image grid expansion + VLM forward
    messages = [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "Hi"}],
        },
    ]
    rendered = processor.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="max",
    )
    assert '[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS]' in rendered
    assert "[IMG]" in rendered

    img = Image.new("RGB", (64, 64), color=(120, 80, 200))
    batch = processor(images=img, text=rendered, add_special_tokens=False)
    input_ids = batch["input_ids"]
    pixel_values = batch["pixel_values"]
    image_sizes = batch["image_sizes"]
    # 64x64 with patch=16, merge=2 -> 2x2 = 4 [IMG] tokens
    assert int((input_ids == model.config.image_token_id).sum().item()) == 4

    cache = model.make_cache()
    assert isinstance(cache[0], ArraysCache)
    assert isinstance(cache[1], ArraysCache)
    assert isinstance(cache[2], KVCache)

    # VisionFeatureCache reuse path
    stored: dict[str, Any] = {}

    class _SimpleVisionCache:
        def get(self, key: Any) -> Any:
            return stored.get(key)

        def put(self, key: Any, val: Any) -> None:
            stored[key] = val

    vcache = _SimpleVisionCache()
    out_vlm = model(
        input_ids,
        pixel_values=pixel_values,
        image_sizes=image_sizes,
        cache=cache,
        vision_cache=vcache,
        _image_key="img-1",
    )
    mx.eval(out_vlm.logits)
    assert "img-1" in stored
    assert out_vlm.logits.dtype == mx.float32
    assert out_vlm.logits.shape[-1] == model.config.text_config.vocab_size

    # 2. Production PrefixCacheStore CoW snapshot & restore parity on hybrid cache
    from heylook_llm.providers.common.prefix_cache import (
        PrefixCacheStore,
        cache_layout_supported,
    )

    assert cache_layout_supported(cache) is True
    store = PrefixCacheStore()
    token_seq = [int(t) for t in input_ids[0].tolist()]
    assert store.store(token_seq, cache) is True

    next_tok = mx.array([[42]], dtype=mx.int32)
    out_a = model.language_model(next_tok, cache=cache)
    mx.eval(out_a.logits)

    restored_cache, matched, _ = store.lookup(token_seq + [42])
    assert matched == len(token_seq)
    assert restored_cache is not None
    out_b = model.language_model(next_tok, cache=restored_cache)
    mx.eval(out_b.logits)
    assert float(mx.max(mx.abs(out_a.logits - out_b.logits)).item()) == 0.0

    # 3. Bundled MTP drafter load + verify/rollback exactness vs autoregressive decode
    drafter, kind = load_drafter(snap)
    assert kind == "mtp"
    assert getattr(drafter, "_heylook_native_drafter", False) is True
    validate_drafter_compatibility(model, drafter, kind)

    lm = model.language_model
    prompt_ids = mx.array([[1, 1005, 1010, 1015, 1020]], dtype=mx.int32)
    draft_block_ids = mx.array([[1025, 1030, 1035, 1040]], dtype=mx.int32)
    followup_tok = mx.array([[1050]], dtype=mx.int32)

    # Reference: prompt + 2 accepted tokens (index 0, 1 -> accepted=1 => keep=2) + followup
    ref_cache = lm.make_cache()
    ref_pre = lm(prompt_ids, cache=ref_cache, return_hidden=True)
    mx.eval(ref_pre.logits, ref_pre.hidden_states[-1])
    for t in range(2):
        r = lm(draft_block_ids[:, t : t + 1], cache=ref_cache)
        mx.eval(r.logits)
    ref_next = lm(followup_tok, cache=ref_cache)
    mx.eval(ref_next.logits)

    # Speculative verify + partial rollback (accepted=1 -> keep 2 of 4) + followup
    spec_cache = lm.make_cache()
    spec_pre = lm(prompt_ids, cache=spec_cache, return_hidden=True)
    mx.eval(spec_pre.logits, spec_pre.hidden_states[-1])
    v_hidden, _, gdn_states = lm.speculative_verify_hidden(draft_block_ids, spec_cache)
    mx.eval(v_hidden)
    kept = lm.rollback_speculative_cache(spec_cache, gdn_states, accepted=1, block_size=4)
    assert kept == 1
    spec_next = lm(followup_tok, cache=spec_cache)
    mx.eval(spec_next.logits)

    rollback_diff = float(mx.max(mx.abs(ref_next.logits - spec_next.logits)).item())
    assert rollback_diff == 0.0, f"MTP rollback diverged from autoregressive decode: {rollback_diff}"

    # 4. Run full MTP drafter lifecycle (reset -> prefill -> draft_block -> accept -> draft_block)
    drafter.reset(model)
    bonus = int(mx.argmax(spec_pre.logits[:, -1, :], axis=-1).item())
    drafter.prefill_from_target_hidden(
        prompt_ids,
        spec_pre.hidden_states[-1],
        bonus,
        sampler=lambda logits: mx.argmax(logits, axis=-1),
        greedy=True,
    )
    drafted = drafter.draft_block(
        bonus,
        spec_pre.hidden_states[-1][:, -1:, :],
        None,
        block_size=4,
        sampler=lambda logits: mx.argmax(logits, axis=-1),
        greedy=True,
    )
    mx.eval(drafted)
    assert drafted.shape == (1, 3)

    verify_in = mx.concatenate(
        [mx.array([[bonus]], dtype=mx.int32), drafted], axis=1
    )
    vh2, _, gdn2 = lm.speculative_verify_hidden(verify_in, spec_cache)
    mx.eval(vh2)
    lm.rollback_speculative_cache(spec_cache, gdn2, accepted=1, block_size=4)
    drafter.accept_verified_tokens(
        vh2,
        drafted,
        accepted=1,
        new_tokens=[int(drafted[0, 0].item()), 1055],
        sampler=lambda logits: mx.argmax(logits, axis=-1),
        greedy=True,
    )
    drafted2 = drafter.draft_block(
        1055,
        vh2[:, 1:2, :],
        None,
        block_size=4,
        sampler=lambda logits: mx.argmax(logits, axis=-1),
        greedy=True,
    )
    mx.eval(drafted2)
    assert drafted2.shape == (1, 3)

    # 5. Non-greedy q-capture on native Mistral5MTPDraftModel (no bind_mtp_drafter needed)
    def _non_greedy_sampler(logits: Any) -> Any:
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        buf = getattr(_non_greedy_sampler, "_heylook_captured_q", None)
        if isinstance(buf, list):
            buf.append(probs[:, -1, :])
        return mx.argmax(logits, axis=-1)

    _non_greedy_sampler._heylook_greedy = False  # type: ignore[attr-defined]
    _non_greedy_sampler._heylook_spec_probs = lambda x: mx.softmax(x, axis=-1)  # type: ignore[attr-defined]
    _non_greedy_sampler._heylook_pending_draft = None  # type: ignore[attr-defined]

    drafter.reset(model)
    drafter.prefill_from_target_hidden(
        prompt_ids,
        spec_pre.hidden_states[-1],
        bonus,
        sampler=_non_greedy_sampler,
        greedy=False,
    )
    drafted_ng = drafter.draft_block(
        bonus,
        spec_pre.hidden_states[-1][:, -1:, :],
        None,
        block_size=4,
        sampler=_non_greedy_sampler,
        greedy=False,
    )
    mx.eval(drafted_ng)
    pending = _non_greedy_sampler._heylook_pending_draft  # type: ignore[attr-defined]
    assert pending is not None
    pending_toks, pending_q = pending
    assert pending_toks.shape == (1, 3)
    assert pending_q.shape == (3, model.config.text_config.vocab_size)


@pytest.mark.unit
def test_mistral5_flash_4way_partition_and_logit_router_bias(tmp_path: Path) -> None:
    mx = _require_metal()
    from heylook_llm.models._primitives.mxfp4 import PartitionedMXFP4Down
    from heylook_llm.models.mistral5 import expert_partitions
    from heylook_llm.models.registry import load_drafter, load_model_and_processor

    flash_params = _tiny_mistral5_params(
        include_vision=False,
        include_mtp=True,
        router_bias_space="logit",
        expert_hidden_dim=7168,
    )
    # Keep tiny snapshot fast: 2 experts, 128-dim latent, 2 layers (ME*E)
    flash_params["hybrid_layer_pattern"] = "ME*E"
    flash_params["n_layers"] = 4
    flash_params["moe"]["num_experts"] = 2
    flash_params["moe"]["num_experts_per_tok"] = 2
    flash_params["moe"]["expert_latent_dim"] = 128
    assert expert_partitions(flash_params["moe"]) == 4

    snap = tmp_path / "mistral5_flash_text_snapshot"
    # Build minimal text-only Flash snapshot
    flash_params_with_v = dict(flash_params)
    flash_params_with_v["vision_encoder"] = _tiny_mistral5_params()["vision_encoder"]
    _build_synthetic_consolidated_snapshot(snap, flash_params_with_v)

    model, processor = load_model_and_processor(snap)
    assert model.layers[0].ffn.logit_bias is True
    assert isinstance(model.layers[0].ffn.experts.fc2, PartitionedMXFP4Down)
    assert model.layers[0].ffn.experts.fc2.parts == 4
    # fc2 weight is repacked to [4 * num_experts, latent, 7168 / 4 / 8]
    assert model.layers[0].ffn.experts.fc2.weight.shape[0] == 4 * 2

    drafter, kind = load_drafter(snap)
    assert kind == "mtp"
    assert isinstance(drafter.layers[0].ffn.experts.fc2, PartitionedMXFP4Down)
    assert drafter.layers[0].ffn.experts.fc2.parts == 4

    # Forward pass through Flash 4-way partitioned trunk
    ids = mx.array([[1, 1005, 1010, 1015]], dtype=mx.int32)
    cache = model.make_cache()
    out = model.language_model(ids, cache=cache)
    mx.eval(out.logits)
    assert out.logits.shape == (1, 4, model.config.text_config.vocab_size)
    assert out.logits.dtype == mx.float32
    del processor


@pytest.mark.unit
def test_pack_mistral5_nano_and_flash_bit_exact_parity(tmp_path: Path) -> None:
    mx = _require_metal()
    import importlib.util

    from heylook_llm.models.mistral5.mtp import (
        _find_mtp_index_shards,
        has_bundled_mistral5_mtp,
    )
    from heylook_llm.models.registry import load_drafter, load_model_and_processor
    from heylook_llm.providers.common.loader_routing import has_bundled_mlx_mtp
    from heylook_llm.providers.common.mlx_pipeline import (
        PipelineAssignment,
        filter_safetensors_for_rank,
    )

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "pack_mistral5.py"
    spec = importlib.util.spec_from_file_location("pack_mistral5", script_path)
    assert spec is not None and spec.loader is not None
    packer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packer)

    # 1. Nano-style (fc2_parts=1) VLM + bundled MTP
    nano_params = _tiny_mistral5_params(include_vision=True, include_mtp=True)
    raw_nano = tmp_path / "raw_nano"
    packed_nano = tmp_path / "packed_nano"
    _build_synthetic_consolidated_snapshot(raw_nano, nano_params)

    summary = packer.pack_mistral5_checkpoint(
        raw_nano,
        packed_nano,
        max_shard_gb=0.0005,
        include_mtp=True,
        verify=True,
        verbose=False,
    )
    assert summary["verified_lazy"] is True
    assert summary["verified_mtp"] is True
    assert summary["packed_keys"] < summary["raw_keys"]
    assert (packed_nano / "model-mtp.safetensors").is_file()
    assert (packed_nano / "model-vision.safetensors").is_file()
    assert (packed_nano / "model-root.safetensors").is_file()
    assert _find_mtp_index_shards(packed_nano) == [packed_nano / "model-mtp.safetensors"]
    assert has_bundled_mistral5_mtp(packed_nano) is True
    assert has_bundled_mlx_mtp(packed_nano) is True

    # Pipeline worker rank owning only the last block skips vision, root, and MTP shards.
    n_blocks = len(load_model_and_processor(packed_nano, lazy=True)[0].layers)
    rank1 = PipelineAssignment(
        rank=1,
        world_size=2,
        start_layer=n_blocks - 1,
        end_layer=n_blocks,
        total_layers=n_blocks,
    )
    rank1_files = {p.name for p in filter_safetensors_for_rank(packed_nano, rank1)}
    assert "model-mtp.safetensors" not in rank1_files
    assert "model-vision.safetensors" not in rank1_files
    assert "model-root.safetensors" not in rank1_files
    assert len(rank1_files) >= 1

    # Bit-exact trunk (text + vision) & bundled MTP parity: raw vs packed
    raw_model, raw_proc = load_model_and_processor(raw_nano)
    packed_model, packed_proc = load_model_and_processor(packed_nano)
    raw_drafter, raw_kind = load_drafter(raw_nano)
    packed_drafter, packed_kind = load_drafter(packed_nano)
    assert raw_kind == packed_kind == "mtp"

    ids = mx.array([[1, 1005, 1010, 1015]], dtype=mx.int32)
    pix = mx.random.normal((1, 3, 64, 64), dtype=mx.float32).astype(mx.bfloat16)
    img_ids = mx.array([[1, 10, 10, 10, 10, 1005]], dtype=mx.int32)

    out_raw = raw_model(img_ids, pixel_values=pix, cache=raw_model.make_cache(), return_hidden=True)
    out_packed = packed_model(
        img_ids, pixel_values=pix, cache=packed_model.make_cache(), return_hidden=True
    )
    mx.eval(out_raw.logits, out_packed.logits, out_raw.hidden_states[-1], out_packed.hidden_states[-1])
    diff_logits = float(mx.max(mx.abs(out_raw.logits - out_packed.logits)).item())
    assert diff_logits == 0.0, f"Packed Nano trunk diverged from raw: {diff_logits}"

    raw_drafter.reset(raw_model)
    packed_drafter.reset(packed_model)
    raw_drafter.prefill_from_target_hidden(
        ids,
        out_raw.hidden_states[-1][:, :4, :],
        1020,
        sampler=lambda lg: mx.argmax(lg, axis=-1),
        greedy=True,
    )
    packed_drafter.prefill_from_target_hidden(
        ids,
        out_packed.hidden_states[-1][:, :4, :],
        1020,
        sampler=lambda lg: mx.argmax(lg, axis=-1),
        greedy=True,
    )
    mx.eval(raw_drafter._seed_hidden, packed_drafter._seed_hidden)
    diff_mtp = float(
        mx.max(
            mx.abs(
                raw_drafter._seed_hidden.astype(mx.float32)
                - packed_drafter._seed_hidden.astype(mx.float32)
            )
        ).item()
    )
    assert diff_mtp == 0.0, f"Packed Nano MTP diverged from raw: {diff_mtp}"
    del raw_proc, packed_proc

    # 2. Flash-style (fc2_parts=4) direct partition-major packing parity
    flash_params = _tiny_mistral5_params(
        include_vision=False,
        include_mtp=True,
        router_bias_space="logit",
        expert_hidden_dim=7168,
    )
    flash_params["hybrid_layer_pattern"] = "ME*E"
    flash_params["n_layers"] = 4
    flash_params["moe"]["num_experts"] = 2
    flash_params["moe"]["num_experts_per_tok"] = 2
    flash_params["moe"]["expert_latent_dim"] = 128
    flash_params["vision_encoder"] = _tiny_mistral5_params()["vision_encoder"]
    raw_flash = tmp_path / "raw_flash"
    packed_flash = tmp_path / "packed_flash"
    _build_synthetic_consolidated_snapshot(raw_flash, flash_params)

    flash_sum = packer.pack_mistral5_checkpoint(
        raw_flash, packed_flash, max_shard_gb=0.05, include_mtp=True, verify=True, verbose=False
    )
    assert flash_sum["verified_lazy"] is True
    assert flash_sum["verified_mtp"] is True
    rf_model, _ = load_model_and_processor(raw_flash)
    pf_model, _ = load_model_and_processor(packed_flash)
    assert pf_model.layers[0].ffn.experts.fc2.weight.shape[0] == 4 * 2
    f_raw = rf_model.language_model(ids, cache=rf_model.make_cache())
    f_packed = pf_model.language_model(ids, cache=pf_model.make_cache())
    mx.eval(f_raw.logits, f_packed.logits)
    assert float(mx.max(mx.abs(f_raw.logits - f_packed.logits)).item()) == 0.0


@pytest.mark.unit
def test_mistral5_engine_description_health_and_observed_kernels(tmp_path: Path) -> None:
    _require_metal()
    from heylook_llm.config import MLXModelConfig
    from heylook_llm.model_importer import checkpoint_health_warnings
    from heylook_llm.models.registry import load_model_and_processor
    from heylook_llm.providers import mlx_describe
    from heylook_llm.providers.mlx_provider import MLXProvider

    params = _tiny_mistral5_params(include_vision=True, include_mtp=True)
    params["vision_encoder"]["patch_size"] = 14
    params["vision_encoder"]["spatial_merge_size"] = 2
    snap = tmp_path / "mistral5_desc"
    _build_synthetic_consolidated_snapshot(snap, params)
    # Simulate a 60 GiB total_size in model.safetensors.index.json to ensure no
    # false "unquantized_large_checkpoint" warning fires on MXFP4 Mistral 5.
    (snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 60 * (1 << 30)},
                "weight_map": {},
            }
        ),
        encoding="utf-8",
    )

    assert checkpoint_health_warnings(snap) == []

    cfg = {
        "model_path": str(snap),
        "modalities": ["text", "vision"],
        "draft_model_path": str(snap),
    }
    cfg_obj = MLXModelConfig(**cfg)
    desc = mlx_describe.describe_static(
        "mistral5-desc",
        cfg,
        cfg_obj,
        written=False,
        derived={"draft_model_path": str(snap), "modalities": ["text", "vision"]},
    )
    warning_codes = [w["code"] for w in (desc.health_warnings or [])]
    assert "unquantized_large_checkpoint" not in warning_codes
    assert "high_default_reasoning_effort" in warning_codes
    assert desc.decoding["model_backend"].value == "native"
    assert desc.vision is not None
    assert desc.vision["patch_align_px"] == 28
    assert desc.speculative["drafter_backend"].value == "native"
    assert desc.speculative["block_size"].value == 4
    assert desc.settings["draft_block_size"].auto == 4

    # Check static_inputs watches params.json and tekken.json
    si = mlx_describe.static_inputs("mistral5-desc", cfg, False, {})
    assert any(f.endswith("params.json") for f in si.files)
    assert any(f.endswith("tekken.json") for f in si.files)

    # Verify describe_observed reports Mistral 5 kernels (not false GDN kernels)
    model, proc = load_model_and_processor(snap)
    provider = MLXProvider("mistral5-desc", cfg, verbose=False)
    provider.model = model
    provider.processor = proc
    provider.is_vlm = True
    observed = provider.describe_observed()
    kernels = observed.decoding["kernels"].value
    assert "gdp_inverse" in kernels
    assert "mxfp4_sorted" in kernels
    assert "bf16_fp32_logits" in kernels
    assert "expert_partition_reduce" not in kernels
    assert "gdn_fused_conv" not in kernels
    assert "native_gdn" not in kernels


@pytest.mark.unit
def test_pixtral_vision_cross_thread_stream_and_feature_cache() -> None:
    mx = _require_metal()
    import threading
    from heylook_llm.models.mistral5 import Mistral5ModelConfig, Mistral5ModelWrapper
    from heylook_llm.providers.common.vision_feature_cache import (
        VisionFeatureCache,
        prepare_per_image_vision_features,
    )

    cfg = Mistral5ModelConfig.from_dict(_tiny_mistral5_params(include_vision=True))
    holder: dict[str, Any] = {}

    def _build_on_load_thread() -> None:
        stream = (
            mx.new_thread_local_stream(mx.default_device())
            if hasattr(mx, "new_thread_local_stream")
            else mx.default_stream(mx.default_device())
        )
        with mx.stream(stream):
            m = Mistral5ModelWrapper(cfg)
            mx.eval(m.parameters())
            holder["model"] = m

    t_load = threading.Thread(target=_build_on_load_thread)
    t_load.start()
    t_load.join()
    model = holder["model"]

    err: list[BaseException] = []
    out: dict[str, Any] = {}

    def _encode_on_worker_thread() -> None:
        try:
            stream = (
                mx.new_thread_local_stream(mx.default_device())
                if hasattr(mx, "new_thread_local_stream")
                else mx.default_stream(mx.default_device())
            )
            with mx.stream(stream):
                pv = [mx.random.normal((3, 64, 64), dtype=mx.float32).astype(mx.bfloat16)]
                vc = VisionFeatureCache(max_entries=8)
                bd1: dict[str, int] = {}
                feat1, hits1, tot1 = prepare_per_image_vision_features(
                    model,
                    {"pixel_values": pv},
                    vision_cache=vc,
                    per_image_keys=("img-key-1",),
                    breakdown=bd1,
                )
                bd2: dict[str, int] = {}
                feat2, hits2, tot2 = prepare_per_image_vision_features(
                    model,
                    {"pixel_values": pv},
                    vision_cache=vc,
                    per_image_keys=("img-key-1",),
                    breakdown=bd2,
                )
                mx.eval(feat1, feat2)
                out["shapes"] = (feat1.shape, feat2.shape)
                out["hits"] = (hits1, tot1, hits2, tot2, bd2)
                out["diff"] = float(mx.max(mx.abs(feat1 - feat2)).item())
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)

    t_work = threading.Thread(target=_encode_on_worker_thread)
    t_work.start()
    t_work.join()
    assert not err, f"Cross-thread Pixtral vision failed: {err[0]!r}"
    assert out["shapes"][0] == (1, 4, cfg.text_config.hidden_size)
    assert out["hits"][:4] == (0, 1, 1, 1)
    assert out["hits"][4]["feature_hits"] == 1
    assert out["diff"] == 0.0


@pytest.mark.unit
def test_mistral5_layer_async_eval_handoff_and_mixed_aspect_encode_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mx = _require_metal()
    from heylook_llm.models.mistral5 import Mistral5ModelConfig, Mistral5ModelWrapper
    from heylook_llm.models.mistral5 import language as m5_lang

    params = _tiny_mistral5_params(include_vision=True, include_mtp=False)
    # 18-slot hybrid pattern -> 9 decoder layers (so decode handoff fires once at layer 8).
    params["n_layers"] = 18
    params["hybrid_layer_pattern"] = "M-ME*E" * 3
    cfg = Mistral5ModelConfig.from_dict(params)
    model = Mistral5ModelWrapper(cfg)
    mx.eval(model.parameters())

    async_calls: list[int] = []
    real_async_eval = mx.async_eval

    def _spy_async_eval(*args: Any) -> None:
        async_calls.append(len(args))
        real_async_eval(*args)

    monkeypatch.setattr(m5_lang.mx, "async_eval", _spy_async_eval)

    # 1. Prefill (> 256 tokens) with cache hands off streams + cache.state on layers 0..N-2.
    toks_prefill = mx.ones((1, 260), dtype=mx.int32)
    c_on = model.language_model.make_cache()
    out_on = model.language_model(toks_prefill, cache=c_on)
    mx.eval(out_on.logits)
    assert len(async_calls) == len(model.language_model.layers) - 1
    assert all(n == 2 for n in async_calls)

    # 2. Cached decode/verify (<= 256 tokens) hands off streams only every 8 layers.
    async_calls.clear()
    tok_step = mx.array([[2, 3, 4]], dtype=mx.int32)
    out_step = model.language_model(tok_step, cache=c_on)
    mx.eval(out_step.logits)
    assert async_calls == [1]

    # 3. Off-switch produces bit-identical prefill & step logits with zero async_eval calls.
    async_calls.clear()
    monkeypatch.setenv("HEYLOOK_MISTRAL5_LAYER_HANDOFF", "0")
    c_off = model.language_model.make_cache()
    out_off = model.language_model(toks_prefill, cache=c_off)
    out_step_off = model.language_model(tok_step, cache=c_off)
    mx.eval(out_off.logits, out_step_off.logits)
    assert async_calls == []
    assert mx.array_equal(out_on.logits, out_off.logits).item()
    assert mx.array_equal(out_step.logits, out_step_off.logits).item()
    monkeypatch.delenv("HEYLOOK_MISTRAL5_LAYER_HANDOFF", raising=False)

    # 4. Mixed-aspect list pixel_values and padded 4D multi-image stack encode 1-by-1 cleanly.
    img_tall = mx.random.normal((3, 64, 32), dtype=mx.float32).astype(mx.bfloat16)
    img_wide = mx.random.normal((3, 32, 64), dtype=mx.float32).astype(mx.bfloat16)
    mx.eval(img_tall, img_wide)

    feat_list = model.encode_image([img_tall, img_wide], image_sizes=[(64, 32), (32, 64)])
    feat_0 = model.encode_image(img_tall, image_sizes=[(64, 32)])
    feat_1 = model.encode_image(img_wide, image_sizes=[(32, 64)])
    padded = mx.zeros((2, 3, 64, 64), dtype=mx.bfloat16)
    padded[0, :, :64, :32] = img_tall
    padded[1, :, :32, :64] = img_wide
    feat_stacked = model.encode_image(padded, image_sizes=[(64, 32), (32, 64)])
    mx.eval(feat_list, feat_0, feat_1, feat_stacked)

    expected = mx.concatenate([feat_0, feat_1], axis=1)
    mx.eval(expected)
    assert feat_list.shape == (1, 4, cfg.text_config.hidden_size)
    assert mx.array_equal(feat_list, expected).item()
    assert mx.array_equal(feat_stacked, expected).item()




