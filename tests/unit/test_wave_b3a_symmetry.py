"""Regression tests for Wave B3A: engine symmetry, parser unification, and MLX split."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_mlx_provider_under_500_loc_and_legacy_helpers_retired():
    mlx_provider_src = (
        REPO_ROOT / "src" / "heylook_llm" / "providers" / "mlx_provider.py"
    ).read_text(encoding="utf-8")
    assert len(mlx_provider_src.splitlines()) < 500
    assert "_get_generation_gate" not in mlx_provider_src

    image_plan_src = (REPO_ROOT / "src" / "heylook_llm" / "image_plan.py").read_text(
        encoding="utf-8"
    )
    assert "mlx_provider" not in image_plan_src

    import heylook_llm.thinking_parser as tp

    assert not hasattr(tp, "HybridThinkingParser")

    vlm_engine_src = (
        REPO_ROOT / "src" / "heylook_llm" / "providers" / "common" / "vlm_engine.py"
    ).read_text(encoding="utf-8")
    assert "def drafting_blocker(" not in vlm_engine_src
    assert "make_apc_manager =" not in vlm_engine_src


@pytest.mark.unit
def test_schema_param_codec_format_tool_call_and_ergo_detection():
    from heylook_llm.tool_calling import (
        SchemaParamCodec,
        format_openai_tool_call,
        infer_tool_parser_name,
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "calc",
                "parameters": {
                    "$defs": {"num": {"type": "number"}},
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "ratio": {"$ref": "#/$defs/num"},
                        "label": {"type": "string"},
                        "flags": {"type": "array"},
                    },
                },
            },
        }
    ]
    root_schema = tools[0]["function"]["parameters"]
    props = SchemaParamCodec.schema_properties(root_schema)
    assert SchemaParamCodec.parse_param_value("42", props["count"], root_schema) == 42
    assert SchemaParamCodec.parse_param_value("3.5", props["ratio"], root_schema) == 3.5
    # Non-finite float literals must not become NaN/Infinity JSON values.
    assert SchemaParamCodec.parse_param_value("NaN", props["ratio"], root_schema) == "NaN"
    assert SchemaParamCodec.parse_param_value("Infinity", props["ratio"], root_schema) == "Infinity"
    # String-only schema preserves numeric-looking literals as strings.
    assert SchemaParamCodec.parse_param_value("007", props["label"], root_schema) == "007"
    assert SchemaParamCodec.parse_param_value("[1, true]", props["flags"], root_schema) == [1, True]

    wire = format_openai_tool_call("calc", {"z": 1, "a": "café"}, 0, call_id="call_1")
    assert wire == {
        "id": "call_1",
        "type": "function",
        "index": 0,
        "function": {"name": "calc", "arguments": '{"a":"café","z":1}'},
    }

    assert infer_tool_parser_name("{% if tools %}<ctrl3>call<ctrl4>{% endif %}") == "ergo"
    # Multi-variant dict and list templates resolve cleanly.
    assert (
        infer_tool_parser_name(
            {
                "default": "{% for m in messages %}{{ m.content }}{% endfor %}",
                "tool_use": "<tool_call>\n<function={function-name}><parameter=x>1</parameter></function></tool_call>",
            }
        )
        == "qwen4"
    )
    assert (
        infer_tool_parser_name(
            [
                {"name": "default", "template": "{{ messages }}"},
                {"name": "tools", "template": "<ctrl3>fn<ctrl4>"},
            ]
        )
        == "ergo"
    )


@pytest.mark.unit
def test_buffered_channel_parsers_share_base_class():
    from heylook_llm.reasoning_parser import (
        GemmaChannelParser,
        HarmonyChannelParser,
        MessageFrameParser,
        RecipientChannelParser,
        _BufferedChannelParser,
    )

    for cls in (
        HarmonyChannelParser,
        RecipientChannelParser,
        MessageFrameParser,
        GemmaChannelParser,
    ):
        assert issubclass(cls, _BufferedChannelParser)


@pytest.mark.unit
def test_symmetric_tool_choice_and_channel_hop_refusals(tmp_path: Path):
    from heylook_llm.config import ChatMessage, ChatRequest
    from heylook_llm.providers import gguf_describe, mlx_describe
    from heylook_llm.providers.base import InvalidGenerationRequest
    from heylook_llm.providers.common.template_info import (
        ModelTemplateInfo,
        validate_thinking_budget_support,
    )
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider
    from heylook_llm.tool_calling import validate_tools_request

    with pytest.raises(InvalidGenerationRequest, match="requires at least one tool"):
        validate_tools_request("m", "<tool_call>", [], "required")

    with pytest.raises(InvalidGenerationRequest, match="unknown tool"):
        validate_tools_request(
            "m",
            "<tool_call>",
            [{"type": "function", "function": {"name": "a"}}],
            {"type": "function", "function": {"name": "missing"}},
        )

    harmony_info = ModelTemplateInfo(has_harmony_structure=True)
    with pytest.raises(InvalidGenerationRequest, match="closed by the engine"):
        validate_thinking_budget_support(harmony_info, budget=64)

    # GGUF provider refuses the same invalid tool_choice and channel-hop budget.
    gguf_prov = LlamaServerProvider("gguf-test", {"model_path": str(tmp_path / "m.gguf")}, False)
    gguf_prov.loaded_chat_template = "<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>final<|message|>"
    gguf_prov.chat_template_caps = {"supports_tools": True}
    with pytest.raises(InvalidGenerationRequest, match="requires at least one tool"):
        gguf_prov._build_payload(
            ChatRequest(messages=[ChatMessage(role="user", content="hi")], tool_choice="required")
        )
    with pytest.raises(InvalidGenerationRequest, match="closed by the engine"):
        gguf_prov._build_payload(
            ChatRequest(
                messages=[ChatMessage(role="user", content="hi")],
                thinking_budget_tokens=64,
            )
        )

    # Both mlx_describe._thinking and gguf_describe._thinking disclose enforced=False on channel-hop templates.
    harmony_tpl = (
        "{% set reasoning_effort = reasoning_effort | default('medium') %}"
        "<|channel|>analysis<|message|>plan<|end|><|start|>assistant<|channel|>final<|message|>"
    )
    (tmp_path / "chat_template.jinja").write_text(harmony_tpl, encoding="utf-8")
    (tmp_path / "m.gguf").write_bytes(b"")
    (tmp_path / "m.jinja").write_text(harmony_tpl, encoding="utf-8")
    mlx_think = mlx_describe._thinking("mlx-h", {"model_path": str(tmp_path)})
    gguf_think = gguf_describe._thinking(
        "gguf-h", {"model_path": str(tmp_path / "m.gguf"), "chat_template_path": str(tmp_path / "m.jinja")}
    )
    assert mlx_think is not None and mlx_think["budget"]["enforced"] is False
    assert gguf_think is not None and gguf_think["budget"]["enforced"] is False


@pytest.mark.unit
def test_gguf_clear_cache_erases_slot_and_witness(monkeypatch, tmp_path: Path):
    from heylook_llm.providers.llama_cache_witness import CacheWitness
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider

    prov = LlamaServerProvider("gguf-cache", {"model_path": str(tmp_path / "m.gguf")}, False)
    # Unloaded -> False.
    assert prov.clear_cache() is False

    prov._base_url = "http://127.0.0.1:19999"
    prov._proc = SimpleNamespace(poll=lambda: None)
    witness = CacheWitness()
    witness.note_line("slot update_slots: id 0 | task 1 | prompt cache is reused")
    prov._cache_witness = witness

    seen: list[tuple[str, str]] = []

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_urlopen(req, timeout=None):
        seen.append((req.full_url, req.get_method()))
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    # Refuses while a generation is active.
    with prov.generation_active():
        assert prov.clear_cache() is False
    assert seen == []

    # Succeeds when idle and clears witness.
    assert prov.clear_cache() is True
    assert seen == [("http://127.0.0.1:19999/slots/0?action=erase", "POST")]
    assert list(witness._events) == []


@pytest.mark.unit
def test_describe_oom_headroom_shared_for_mlx_and_gguf(monkeypatch):
    from heylook_llm.providers.base import describe_oom_headroom

    fake_report = SimpleNamespace(
        kv_headroom_gb=1.2,
        working_set_gb=128.0,
        sysctl_suggest_mb=163840,
    )
    monkeypatch.setattr("heylook_llm.ram_fit.fit_for_config", lambda *_a, **_k: fake_report)

    mlx_msg = describe_oom_headroom(
        "m-mlx", {"model_path": "/fake"}, engine_label="MLX", hard_working_set=True
    )
    gguf_msg = describe_oom_headroom(
        "m-gguf", {"model_path": "/fake.gguf"}, engine_label="llama-server", hard_working_set=False
    )
    assert "MLX compute error" in mlx_msg
    assert "iogpu.wired_limit_mb=163840" in mlx_msg
    assert "context_length" in mlx_msg
    assert "llama-server compute error" in gguf_msg
    assert "ctx_size / n_ubatch" in gguf_msg


@pytest.mark.unit
def test_mlx_static_inputs_dedup_and_native_drafter_block_size(mock_mlx, tmp_path: Path):
    from heylook_llm.config import MLXModelConfig
    from heylook_llm.providers import mlx_describe

    model_dir = tmp_path / "model"
    draft_dir = tmp_path / "draft"
    adapter_dir = tmp_path / "adapter"
    model_dir.mkdir()
    draft_dir.mkdir()
    adapter_dir.mkdir()
    (draft_dir / "config.json").write_text(
        json.dumps({"model_type": "nemochonk_mtp"}), encoding="utf-8"
    )

    cfg = {
        "model_path": str(model_dir),
        "draft_model_path": str(draft_dir),
    }
    si = mlx_describe.static_inputs(
        "test-m", {**cfg, "adapter_path": str(adapter_dir)}, False, {}
    )
    assert len(si.files) == len(set(si.files)), "static_inputs must not duplicate paths"
    assert str(model_dir / "model.safetensors.index.json") in si.files
    assert str(draft_dir / "config.json") in si.files
    assert str(adapter_dir / "adapter_config.json") in si.files

    desc = mlx_describe.describe_static(
        "test-m", cfg, MLXModelConfig(**cfg), written=False, derived={}
    )
    assert desc.speculative["drafter_backend"].value == "native"
    assert desc.speculative["block_size"].value == 4
    assert desc.decoding["continue_final_message"].value == "any_turn"
    assert desc.cache["warm_open_user_turn"].value is True


@pytest.mark.unit
def test_mlx_observed_key_parity_diffusion_cache_and_dropped_drafter(tmp_path: Path):
    from helpers.metal import require_metal
    from heylook_llm.config import MLXModelConfig
    from heylook_llm.providers import contract, mlx_describe

    require_metal("observe_mlx_provider probes real MLX primitives")

    cfg = {"model_path": str(tmp_path), "draft_model_path": str(tmp_path / "bad-draft")}
    static = mlx_describe.describe_static(
        "diff-m", cfg, MLXModelConfig(**cfg), written=True, derived={}
    )

    prov = SimpleNamespace(
        model_id="diff-m",
        config=dict(cfg),
        is_diffusion=True,
        is_vlm=False,
        model=SimpleNamespace(
            _pipeline_assignment=None,
            language_model=SimpleNamespace(),
        ),
        _apc=None,
        _draft=None,
        drafter_skipped="drafter bad-draft not used: incompatible",
        loaded_chat_template=None,
        _strategies={},
        _prefix_snapshot_report=None,
    )

    obs = mlx_describe.observe_mlx_provider(prov)
    merged = contract.with_observed(static, obs)

    for slot in ("settings", "cache", "speculative", "decoding"):
        assert set(getattr(static, slot)) == set(getattr(merged, slot)), f"slot {slot} drifted"

    for key, fact in merged.cache.items():
        assert fact.provenance == "not_applicable", (key, fact)
        assert fact.value is None, (key, fact)

    assert merged.decoding["runner"].value == "diffusion"
    assert merged.decoding["continue_final_message"].provenance == "not_applicable"
    assert merged.speculative["drafter"].value is None
    assert merged.speculative["drafter"].provenance == "observed"
    assert merged.speculative["type"].value is None
    assert merged.settings["draft_model_path"].value is None
    assert merged.settings["draft_model_path"].provenance == "observed"


@pytest.mark.unit
def test_gguf_observed_dropped_drafter_and_rpc_fallback(tmp_path: Path):
    from heylook_llm.config import GGUFModelConfig
    from heylook_llm.providers import contract, gguf_describe
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider

    cfg = {
        "model_path": str(tmp_path / "m.gguf"),
        "draft_model_path": str(tmp_path / "d.gguf"),
        "spec_type": "ngram-simple",
        "rpc": "peer:50052",
        "tensor_split": "80,20",
    }
    static = gguf_describe.describe_static(
        "g-m", cfg, GGUFModelConfig(**cfg), written=True, derived={}
    )
    assert static.decoding["continue_final_message"].value == "trailing_assistant_only"
    assert static.cache["warm_open_user_turn"].value is False

    prov = LlamaServerProvider("g-m", dict(cfg), False)
    prov.running_ctx = 8192
    prov.drafter_skipped = "drafter d.gguf incompatible"
    prov._rpc_fallback_reason = "RPC peer unreachable; running solo"
    prov._record_load_report(512, 4096, "600", "default")
    merged = contract.with_observed(static, prov.describe_observed())

    assert merged.settings["draft_model_path"].value is None
    assert merged.settings["spec_type"].value is None
    assert merged.settings["rpc"].value == "single-node (fallback)"
    assert merged.settings["tensor_split"].value is None
    assert merged.speculative["drafter"].value is None
    assert merged.speculative["type"].value is None


@pytest.mark.unit
def test_sync_template_info_body_eliminates_split_brain():
    from heylook_llm.providers.common.template_info import (
        ModelTemplateInfo,
        sync_template_info_body,
    )

    disk_info = ModelTemplateInfo(
        chat_template="{{ messages }}",
        special_tokens=frozenset({"<|im_end|>"}),
        template_source="jinja",
    )
    live_body = (
        "{% if enable_thinking %}<think></think>{% endif %}"
        "{% if tools %}<tool_call>{% endif %}"
    )
    synced = sync_template_info_body(disk_info, live_body)
    assert synced.chat_template == live_body
    assert synced.has_thinking_markers is True
    assert synced.supports_enable_thinking is True
    assert synced.special_tokens == frozenset({"<|im_end|>"})
    assert synced.template_source == "jinja"
