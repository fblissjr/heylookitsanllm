"""Unit tests for multi-axis post-prefix MLX LLM activation steering."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter, ValidationError


def _write_raw_safetensors_header_only(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a valid safetensors file using stdlib only (no MLX dependency)."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blobs: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


def _write_fake_mlx_checkpoint_and_pack(
    model_dir: Path,
    *,
    model_type: str = "qwen4_moe",
    hidden_size: int = 4,
    num_layers: int = 8,
    axes: list[str] | None = None,
    steer_layers: list[int] | None = None,
    with_pack: bool = True,
    apply_in_thinking: bool = False,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "text_config": {
                    "model_type": model_type,
                    "hidden_size": hidden_size,
                    "num_hidden_layers": num_layers,
                },
            }
        ),
        encoding="utf-8",
    )
    if not with_pack:
        return model_dir

    ax_list = axes or ["warm", "concise"]
    layers_list = steer_layers or [4, 5]
    k = len(ax_list)
    l_cnt = len(layers_list)

    uv_floats: list[float] = []
    for axis_i in range(k):
        for _ in range(l_cnt):
            vec = [0.0] * hidden_size
            vec[axis_i % hidden_size] = 1.0
            uv_floats.extend(vec)
    ls_floats = [1.0] * (k * l_cnt)
    mn_floats = [10.0] * l_cnt

    pack_dir = model_dir / "steering_axes"
    _write_raw_safetensors_header_only(
        pack_dir / "model.safetensors",
        {
            "unit_vectors": (
                "F32",
                [k, l_cnt, hidden_size],
                struct.pack(f"<{len(uv_floats)}f", *uv_floats),
            ),
            "layer_scales": (
                "F32",
                [k, l_cnt],
                struct.pack(f"<{len(ls_floats)}f", *ls_floats),
            ),
            "layer_median_norms": (
                "F32",
                [l_cnt],
                struct.pack(f"<{len(mn_floats)}f", *mn_floats),
            ),
            "layer_indices": (
                "I32",
                [l_cnt],
                struct.pack(f"<{l_cnt}i", *layers_list),
            ),
        },
        metadata={
            "format": "heylook_steering_axes_v1",
            "base_model_type": model_type,
            "axes": ",".join(ax_list),
            "steer_layers": ",".join(str(i) for i in layers_list),
        },
    )
    (pack_dir / "config.json").write_text(
        json.dumps(
            {
                "format": "heylook_steering_axes_v1",
                "base_model_type": model_type,
                "hidden_size": hidden_size,
                "num_hidden_layers": num_layers,
                "axes": ax_list,
                "steer_layers": layers_list,
                "single_axis_rel_norm": 0.02,
                "max_total_rel_norm": 0.04,
                "min_weight": -2.0,
                "max_weight": 2.0,
                "apply_in_thinking": apply_in_thinking,
            }
        ),
        encoding="utf-8",
    )
    return model_dir


def test_offline_discovery_sidecar_sibling_and_path_free_contract(tmp_path):
    from heylook_llm.capabilities import effective_capabilities
    from heylook_llm.providers.common.steering_axes import (
        public_steering_contract,
        resolve_mlx_steering_axes_source,
    )
    from heylook_llm.providers.contract import describe

    parent = tmp_path / "models"
    donor = _write_fake_mlx_checkpoint_and_pack(
        parent / "Qwen4-Donor-8bit",
        model_type="qwen4_moe",
        hidden_size=8,
        num_layers=12,
        axes=["warm", "concise", "direct"],
        steer_layers=[6, 8, 9],
    )
    sibling = _write_fake_mlx_checkpoint_and_pack(
        parent / "Qwen4-Sibling-4bit",
        model_type="qwen4_moe",
        hidden_size=8,
        num_layers=12,
        with_pack=False,
    )
    mismatch_dim = _write_fake_mlx_checkpoint_and_pack(
        parent / "Qwen4-Small-4bit",
        model_type="qwen4_moe",
        hidden_size=4,
        num_layers=12,
        with_pack=False,
    )

    donor_src = resolve_mlx_steering_axes_source(donor)
    assert donor_src is not None
    assert donor_src["source"] == "sidecar"
    assert donor_src["axes"] == ["warm", "concise", "direct"]

    sib_src = resolve_mlx_steering_axes_source(sibling)
    assert sib_src is not None
    assert sib_src["source"] == "sibling"
    assert sib_src["axes"] == ["warm", "concise", "direct"]

    assert resolve_mlx_steering_axes_source(mismatch_dim) is None

    pub = public_steering_contract(sib_src)
    assert pub == {
        "source": "sibling",
        "pack": "steering_axes/model.safetensors",
        "axes": ["warm", "concise", "direct"],
        "min_weight": -2.0,
        "max_weight": 2.0,
        "layers": [6, 8, 9],
        "apply_in_thinking": False,
    }
    assert "/" not in pub["source"]
    assert not str(pub["pack"]).startswith("/")

    mc_with = SimpleNamespace(
        id="sib",
        provider="mlx",
        capabilities=None,
        config={"model_path": str(sibling), "modalities": ["text"]},
    )
    caps_with = effective_capabilities(mc_with)
    assert "steering" in caps_with

    mc_without = SimpleNamespace(
        id="small",
        provider="mlx",
        capabilities=None,
        config={"model_path": str(mismatch_dim), "modalities": ["text"]},
    )
    caps_without = effective_capabilities(mc_without)
    assert "steering" not in caps_without

    desc = describe(mc_with)
    assert desc.steering is not None
    assert desc.steering["axes"] == ["warm", "concise", "direct"]
    assert desc.steering["source"] == "sibling"


def test_steering_schema_preset_roundtrip_and_bounds():
    from heylook_llm.config import ChatMessage, ChatRequest
    from heylook_llm.preset_io import (
        diff_preset,
        parse_preset_json,
        parse_preset_markdown,
        serialize_preset_json,
        serialize_preset_markdown,
    )
    from heylook_llm.schema.messages import MessageCreateRequest
    from heylook_llm.schema.sampler_params import SamplerParams

    req = ChatRequest(
        model="m",
        messages=[ChatMessage(role="user", content="hi")],
        steering={"warm": 0.5, "concise": 0.0, "direct": -1.25},
    )
    # Near-zero entries normalize out cleanly.
    assert req.steering == {"warm": 0.5, "direct": -1.25}

    msg_req = MessageCreateRequest(
        model="m",
        max_tokens=32,
        messages=[{"role": "user", "content": "hi"}],
        steering={"warm": 0.0},
    )
    assert msg_req.steering is None

    adapter = TypeAdapter(SamplerParams)
    bag = adapter.validate_python({"temperature": 0.7, "steering": {"warm": 0.6}})
    assert bag == {"temperature": 0.7, "steering": {"warm": 0.6}}

    with pytest.raises(ValidationError):
        adapter.validate_python({"steering": {"warm": 2.5}})
    with pytest.raises(ValidationError):
        adapter.validate_python({"steering": {"bad axis!": 0.5}})

    preset_dict = {
        "name": "Warm & Concise",
        "system_prompt": "Be helpful.",
        "params": {"temperature": 0.8, "steering": {"concise": -0.3, "warm": 0.5}},
    }
    md = serialize_preset_markdown(preset_dict)
    assert '  steering: {"concise":-0.3,"warm":0.5}' in md
    parsed_md = parse_preset_markdown(md)
    assert parsed_md.params == {"temperature": 0.8, "steering": {"concise": -0.3, "warm": 0.5}}

    js = serialize_preset_json(preset_dict)
    parsed_js = parse_preset_json(js)
    assert parsed_js.params == parsed_md.params

    # Key order differences do not produce false param diffs.
    existing = {
        "name": "Warm & Concise",
        "system_prompt": "Be helpful.",
        "params": {"temperature": 0.8, "steering": {"warm": 0.5, "concise": -0.3}},
    }
    changed, p_diffs, _, _ = diff_preset(existing, parsed_md)
    assert not changed
    assert p_diffs == ()


def test_builder_cli_offline_helpers(tmp_path):
    import sys

    repo_scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(repo_scripts) not in sys.path:
        sys.path.insert(0, str(repo_scripts))
    import build_llm_steering_pack as cli

    layers = cli.select_default_steer_layers(40, band=(0.50, 0.85), max_layers=8)
    assert layers[0] == 20
    assert layers[-1] == 33
    assert len(layers) == 8

    parent = tmp_path / "family"
    src = _write_fake_mlx_checkpoint_and_pack(
        parent / "Model-8bit",
        model_type="qwen3_5",
        hidden_size=16,
        num_layers=24,
        axes=["warm", "socratic"],
        steer_layers=[12, 16, 20],
    )
    sib = _write_fake_mlx_checkpoint_and_pack(
        parent / "Model-4bit",
        model_type="qwen3_5",
        hidden_size=16,
        num_layers=24,
        with_pack=False,
    )
    status = cli.inspect_llm_steering_status(src)
    assert status["supports_steering"] is True
    assert status["steering_source"] == "sidecar"
    assert status["engine_steering"]["axes"] == ["warm", "socratic"]

    synced = cli.sync_steering_pack_to_siblings(src)
    assert synced == [{"sibling": "Model-4bit", "status": "synced"}]
    sib_status = cli.inspect_llm_steering_status(sib)
    assert sib_status["steering_source"] == "sidecar"


class _StandardLayer:
    """Simulates a standard MLX DecoderLayer(x, mask=None, cache=None)."""

    def __call__(self, x, mask=None, cache=None):
        return x


class _StandardTextModel:
    def __init__(self, *, n_layers: int, hidden_size: int, hc_count: int = 1, vocab_size: int = 32):
        self.args = SimpleNamespace(
            hidden_size=hidden_size,
            hc_count=hc_count,
            vocab_size=vocab_size,
        )
        self.layers = [_StandardLayer() for _ in range(n_layers)]
        self.hyper_connection_mixer = object() if hc_count > 1 else None

    def __call__(self, inputs, mask=None, cache=None):
        import mlx.core as mx

        b, t = inputs.shape
        d_full = self.args.hidden_size * self.args.hc_count
        h = mx.zeros((b, t, d_full), dtype=mx.float32)
        # Pass a 2-D float causal mask as positional arg[1] to verify it is
        # never mistaken for integer input_ids.
        causal_mask = mx.zeros((t, t), dtype=mx.float32) if t > 1 else None
        for layer in self.layers:
            h = layer(h, causal_mask, cache=cache)
        return h


def test_mlx_runtime_prefill_bypass_decode_masking_mtp_thinking_and_hc(tmp_path):
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    from heylook_llm.providers.base import InvalidGenerationRequest
    from heylook_llm.providers.common.cot_thermostat import CotThermostatSession
    from heylook_llm.providers.common.steering_axes import (
        prepare_steering_axes,
        resolve_mlx_steering_axes_source,
    )

    model_dir = _write_fake_mlx_checkpoint_and_pack(
        tmp_path / "Qwen4-Test",
        model_type="qwen4_moe",
        hidden_size=4,
        num_layers=6,
        axes=["warm", "concise"],
        steer_layers=[3],
    )
    src = resolve_mlx_steering_axes_source(model_dir)
    assert src is not None

    # Special/structural token IDs: 1=<think>, 2=</think>, 3=<|im_end|>
    fake_tok = SimpleNamespace(
        all_special_ids=[3],
        eos_token_id=3,
        bos_token_id=None,
        pad_token_id=None,
        added_tokens_decoder={
            1: SimpleNamespace(content="<think>", special=False),
            2: SimpleNamespace(content="</think>", special=False),
            3: SimpleNamespace(content="<|im_end|>", special=True),
        },
        encode=lambda s, add_special_tokens=False: (
            [1] if s == "<think>" else [2] if s == "</think>" else [3] if s == "<|im_end|>" else [10, 11]
        ),
    )

    tm = _StandardTextModel(n_layers=6, hidden_size=4, hc_count=4, vocab_size=32)
    lm = SimpleNamespace(args=tm.args, config=tm.args, model=tm)
    model = SimpleNamespace(config=tm.args, language_model=lm)

    handle = prepare_steering_axes(model, src, tokenizer=fake_tok)
    assert handle.hc_count == 4
    assert handle.axes == ("warm", "concise")

    with pytest.raises(InvalidGenerationRequest, match="unknown_axis"):
        handle.validate_weights({"unknown_axis": 0.5}, model_id="Qwen4-Test")

    phase_sess = CotThermostatSession(
        enabled=True,
        starts_inside_thinking=True,
        think_open_id=1,
        think_close_id=2,
        scale=1.0,
    )
    assert phase_sess.phase == "prefill"

    with handle.request_session({"warm": 1.0, "concise": -0.5}, phase_session=phase_sess):
        # 1. Prefill phase: exact 0.0 delta across all tokens -> 100% PrefixCacheStore parity!
        prefill_ids = mx.array([[10, 11, 12, 13]], dtype=mx.int32)
        out_prefill = tm(prefill_ids)
        mx.eval(out_prefill)
        assert float(mx.max(mx.abs(out_prefill)).item()) == 0.0

        # Transition to decode (first token 10 is still inside thinking)
        phase_sess.finish_prefill(10)
        assert phase_sess.phase == "decode"
        assert phase_sess.in_thinking is True

        # 2. T == 1 inside <think>: exact 0.0 bypass.
        out_think_t1 = tm(mx.array([[11]], dtype=mx.int32))
        mx.eval(out_think_t1)
        assert float(mx.max(mx.abs(out_think_t1)).item()) == 0.0

        # 3. Multi-token MTP verify block crossing </think> (token 2) and ending with <|im_end|> (token 3):
        #    [11 (in think), 2 (</think>), 14 (visible word), 3 (<|im_end|>)]
        mtp_ids = mx.array([[11, 2, 14, 3]], dtype=mx.int32)
        out_mtp = tm(mtp_ids)
        mx.eval(out_mtp)
        # Positions 0 (in think), 1 (</think> itself), and 3 (<|im_end|> special) must all be exact 0.0!
        assert float(mx.max(mx.abs(out_mtp[:, 0, :])).item()) == 0.0
        assert float(mx.max(mx.abs(out_mtp[:, 1, :])).item()) == 0.0
        assert float(mx.max(mx.abs(out_mtp[:, 3, :])).item()) == 0.0

        # Position 2 (visible token 14 strictly after </think>) receives the steered delta
        # tiled identically across all 4 Hyper-Connection streams!
        pos2 = out_mtp[0, 2, :]  # [16] = 4 streams x 4 dims
        s0 = pos2[0:4]
        s1 = pos2[4:8]
        s2 = pos2[8:12]
        s3 = pos2[12:16]
        assert float(mx.max(mx.abs(s0 - s1)).item()) == 0.0
        assert float(mx.max(mx.abs(s0 - s2)).item()) == 0.0
        assert float(mx.max(mx.abs(s0 - s3)).item()) == 0.0
        assert float(s0[0].item()) > 0.0  # +warm on dim 0
        assert float(s0[1].item()) < 0.0  # -concise on dim 1

        # Verify smooth tanh L2 norm cap holds per stream (<= max_total_rel_norm * median_norm = 0.04 * 10.0 = 0.4).
        stream_l2 = math.sqrt(sum(float(v) ** 2 for v in s0.tolist()))
        assert 0.0 < stream_l2 <= 0.4 + 1e-5

        # Sequential decode after observing </think> matches MTP position 2 bit-for-bit!
        phase_sess.observe_token(2)
        assert phase_sess.in_thinking is False
        out_seq = tm(mx.array([[14]], dtype=mx.int32))
        mx.eval(out_seq)
        assert float(mx.max(mx.abs(out_seq[0, 0, :] - pos2)).item()) == 0.0

        # Protected special token <|im_end|> (id=3) outside thinking is still masked to exact 0.0!
        out_eos = tm(mx.array([[3]], dtype=mx.int32))
        mx.eval(out_eos)
        assert float(mx.max(mx.abs(out_eos)).item()) == 0.0

    handle.detach()
    assert type(tm) is _StandardTextModel
    assert type(tm.layers[3]) is _StandardLayer


def test_gguf_refusal_and_conversation_generate_axis_filtering():
    pytest.importorskip("mlx.core", exc_type=ImportError)
    from heylook_llm.config import ChatMessage, ChatRequest
    from heylook_llm.conversation_generate_api import _build_chat_request
    from heylook_llm.providers.base import InvalidGenerationRequest
    from heylook_llm.providers.llama_server_provider import LlamaServerProvider

    # 1. GGUF refuses explicit steering with 400 InvalidGenerationRequest
    gguf_prov = LlamaServerProvider(
        model_id="gguf-test",
        config={"model_path": "dummy.gguf"},
        verbose=False,
    )
    req_steered = ChatRequest(
        model="gguf-test",
        messages=[ChatMessage(role="user", content="hello")],
        steering={"warm": 0.5},
    )
    with pytest.raises(InvalidGenerationRequest, match="gguf"):
        gguf_prov._build_payload(req_steered)

    # 2. conversation_generate_api filters steering to model's offered axes and strips on non-steering models
    conv = {"params": {"temperature": 0.7, "steering": {"warm": 0.6, "other": -0.4}}}
    rows = [{"role": "user", "content_blocks": [{"type": "text", "text": "hello"}]}]

    built_steered = _build_chat_request(
        conv,
        rows,
        ["chat", "steering"],
        "mlx-model",
        {},
        continuing=False,
        dropped={"images": 0, "audio": 0, "video": 0},
        media={},
        steering_axes={"warm", "concise"},
    )
    assert built_steered.steering == {"warm": 0.6}

    built_unsteered = _build_chat_request(
        conv,
        rows,
        ["chat"],
        "gguf-model",
        {},
        continuing=False,
        dropped={"images": 0, "audio": 0, "video": 0},
        media={},
        steering_axes=None,
    )
    assert built_unsteered.steering is None


def test_builder_cli_build_passes_fresh_cache_and_writes_safetensors_atomically(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    import sys

    repo_scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(repo_scripts) not in sys.path:
        sys.path.insert(0, str(repo_scripts))
    import build_llm_steering_pack as cli
    import mlx_vlm.utils as vlm_utils

    model_dir = _write_fake_mlx_checkpoint_and_pack(
        tmp_path / "Qwen4-Synthetic",
        model_type="qwen4_moe_text",
        hidden_size=4,
        num_layers=6,
        with_pack=False,
    )

    class _CacheRequiringLayer:
        def __call__(self, x, cache=None):
            assert cache is not None and len(cache) == 6
            return x

    class _FakeLM:
        def __init__(self):
            self.args = SimpleNamespace(hidden_size=4, hc_count=4, vocab_size=32)
            self.config = self.args
            self._rope_deltas = "stale"
            self.cache_calls = 0
            self.model = SimpleNamespace(
                args=self.args,
                layers=[_CacheRequiringLayer() for _ in range(6)],
                hyper_connection_mixer=object(),
            )

        def make_cache(self):
            self.cache_calls += 1
            return [SimpleNamespace(offset=0) for _ in range(6)]

        def __call__(self, inp, cache=None):
            assert cache is not None
            assert self._rope_deltas is None
            b, t = inp.shape
            # Signal varies slightly with token ids so contrastive means are non-zero.
            base = (inp.astype(mx.float32)[..., None] * 0.05) + mx.array(
                [[[1.0, 0.5, -0.25, 0.75]]], dtype=mx.float32
            )
            h = mx.tile(base, (1, 1, 4))
            for layer in self.model.layers:
                h = layer(h, cache=cache)
            return SimpleNamespace(logits=h)

    class _FakeTok:
        def apply_chat_template(self, messages, **_kwargs):
            return "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"

        def encode(self, text, add_special_tokens=False):
            return [1 + (ord(ch) % 20) for ch in text[:24]]

    fake_lm = _FakeLM()
    fake_model = SimpleNamespace(config=fake_lm.args, language_model=fake_lm)
    monkeypatch.setattr(vlm_utils, "load", lambda *_a, **_kw: (fake_model, SimpleNamespace(tokenizer=_FakeTok())))

    result = cli.build_llm_steering_pack(
        model_dir,
        axes_contrasts={"warm": ("Be warm.", "Be cold.")},
        layer_band=(0.50, 0.85),
        max_steered_layers=2,
        overwrite=True,
    )
    assert result["status"] == "built"
    assert result["hc_count"] == 4
    assert fake_lm.cache_calls > 0

    pack_dir = model_dir / "steering_axes"
    assert (pack_dir / "model.safetensors").is_file()
    assert (pack_dir / "config.json").is_file()
    assert not list(pack_dir.glob(".model.tmp.*"))

    status = cli.inspect_llm_steering_status(model_dir)
    assert status["supports_steering"] is True
    assert status["steering_source"] == "sidecar"
    assert status["engine_steering"]["axes"] == ["warm"]


