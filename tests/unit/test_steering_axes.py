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
    write_site: str | None = None,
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
            **({"write_site": write_site} if write_site is not None else {}),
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
                **({"write_site": write_site} if write_site is not None else {}),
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


def test_pre_gr_write_attn_discovery_validation_and_schema_neutrality(tmp_path):
    from heylook_llm.providers.common.steering_axes import (
        WRITE_SITE_POST_LAYER,
        WRITE_SITE_PRE_GR_WRITE_ATTN,
        public_steering_contract,
        resolve_mlx_steering_axes_source,
    )

    valid_dir = _write_fake_mlx_checkpoint_and_pack(
        tmp_path / "Qwen4-PreGR",
        model_type="qwen4_moe",
        hidden_size=4,
        num_layers=8,
        axes=["entropy", "anti_loop", "brevity"],
        steer_layers=[3, 7],
        write_site=WRITE_SITE_PRE_GR_WRITE_ATTN,
    )
    src = resolve_mlx_steering_axes_source(valid_dir)
    assert src is not None
    assert src["write_site"] == WRITE_SITE_PRE_GR_WRITE_ATTN
    # Public /v1/models contract stays schema-neutral (no extra wire keys).
    pub = public_steering_contract(src)
    assert set(pub.keys()) == {
        "source",
        "pack",
        "axes",
        "min_weight",
        "max_weight",
        "layers",
        "apply_in_thinking",
    }

    default_dir = _write_fake_mlx_checkpoint_and_pack(
        tmp_path / "Qwen4-Default",
        model_type="qwen4_moe",
        hidden_size=4,
        num_layers=8,
        axes=["entropy"],
        steer_layers=[3],
    )
    default_src = resolve_mlx_steering_axes_source(default_dir)
    assert default_src is not None
    assert default_src["write_site"] == WRITE_SITE_POST_LAYER

    bad_dir = _write_fake_mlx_checkpoint_and_pack(
        tmp_path / "isolated" / "Qwen4-BadSite",
        model_type="qwen4_moe",
        hidden_size=4,
        num_layers=8,
        axes=["entropy"],
        steer_layers=[3],
        write_site="bogus_site",
    )
    assert resolve_mlx_steering_axes_source(bad_dir) is None


def test_pre_gr_write_attn_standard_and_batch_invariant_recursive_qsa(tmp_path):
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    from heylook_llm.providers.common.cot_thermostat import CotThermostatSession
    from heylook_llm.providers.common.steering_axes import (
        WRITE_SITE_PRE_GR_WRITE_ATTN,
        _STEERING_ATTN_ATTR,
        _install_qwen4_steering_hooks_on_class,
        prepare_steering_axes,
        resolve_mlx_steering_axes_source,
    )

    model_dir = _write_fake_mlx_checkpoint_and_pack(
        tmp_path / "Qwen4-PreGR-Live",
        model_type="qwen4_moe",
        hidden_size=4,
        num_layers=4,
        axes=["entropy", "anti_loop"],
        steer_layers=[1, 3],
        write_site=WRITE_SITE_PRE_GR_WRITE_ATTN,
    )
    src = resolve_mlx_steering_axes_source(model_dir)
    assert src is not None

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

    class _FakeSubAttn:
        def __call__(self, mixed, mask=None, cache=None, position_ids=None):
            return mx.zeros_like(mixed)

    class _FakeGRLayer:
        def __init__(self, *, is_linear: bool, branch_gates: list[float]):
            self.is_linear = is_linear
            self._gates = branch_gates
            if is_linear:
                self.linear_attn = _FakeSubAttn()
            else:
                self.self_attn = _FakeSubAttn()

        def __call__(self, hidden_states, input_ids, mask=None, cache=None, position_ids=None):
            b, t, _ = hidden_states.shape
            mixed = mx.zeros((b, t, 4), dtype=hidden_states.dtype)
            if self.is_linear:
                branch = self.linear_attn(mixed, mask=mask, cache=cache)
            else:
                branch = self.self_attn(mixed, mask=mask, cache=cache, position_ids=position_ids)
            gates = mx.array(self._gates, dtype=hidden_states.dtype)[None, None, :, None]
            inj = (branch[..., None, :] * gates).reshape(*hidden_states.shape)
            return hidden_states + inj

    class _FakeGRTextModel:
        def __init__(self):
            self.args = SimpleNamespace(hidden_size=4, hc_count=4, vocab_size=32)
            # L1 is linear (GDN), L3 is QSA; Branch 2 is silent (0.0) on L3, Branch 3 is silent on L1.
            self.layers = [
                _FakeGRLayer(is_linear=True, branch_gates=[0.0, 0.0, 0.0, 0.0]),
                _FakeGRLayer(is_linear=True, branch_gates=[0.0, 0.5, 1.0, 0.0]),
                _FakeGRLayer(is_linear=True, branch_gates=[0.0, 0.0, 0.0, 0.0]),
                _FakeGRLayer(is_linear=False, branch_gates=[1.0, 0.25, 0.0, 0.5]),
            ]
            self.hyper_connection_mixer = object()

        def __call__(self, inputs):
            b, t = inputs.shape
            h = mx.zeros((b, t, 16), dtype=mx.float32)
            for ly in self.layers:
                h = ly(h, inputs)
            return h

    tm = _FakeGRTextModel()
    lm = SimpleNamespace(args=tm.args, config=tm.args, model=tm)
    model = SimpleNamespace(config=tm.args, language_model=lm)
    orig_gdn_cls = type(tm.layers[1].linear_attn)
    orig_qsa_cls = type(tm.layers[3].self_attn)

    handle = prepare_steering_axes(model, src, tokenizer=fake_tok)
    assert handle.write_site == WRITE_SITE_PRE_GR_WRITE_ATTN
    assert handle.report.write_site == WRITE_SITE_PRE_GR_WRITE_ATTN

    # Deltas are NOT tiled by hc_count=4: shape stays [1, 1, 4].
    _, deltas = handle.compile_layer_deltas({"entropy": 1.0})
    assert deltas[1].shape == (1, 1, 4)
    assert deltas[3].shape == (1, 1, 4)
    d0 = float(deltas[3][0, 0, 0].item())
    assert d0 > 0.0

    phase_sess = CotThermostatSession(
        enabled=True,
        starts_inside_thinking=True,
        think_open_id=1,
        think_close_id=2,
        scale=1.0,
    )

    with handle.request_session({"entropy": 1.0}, phase_session=phase_sess):
        # 1. Prefill bypasses completely.
        out_pre = tm(mx.array([[10, 11, 12]], dtype=mx.int32))
        mx.eval(out_pre)
        assert float(mx.max(mx.abs(out_pre)).item()) == 0.0

        # 2. Decode outside thinking: GR Write branch gates scale the single 4-D delta.
        # L1 gates=[0.0, 0.5, 1.0, 0.0], L3 gates=[1.0, 0.25, 0.0, 0.5] -> sum=[1.0, 0.75, 1.0, 0.5].
        phase_sess.finish_prefill(2)  # closes thinking
        out_dec = tm(mx.array([[10]], dtype=mx.int32))
        mx.eval(out_dec)
        branches = out_dec.reshape(1, 1, 4, 4)[0, 0, :, 0].tolist()
        assert branches == pytest.approx([1.0 * d0, 0.75 * d0, 1.0 * d0, 0.5 * d0], abs=1e-5)

        # 3. Structural EOS token (id=3) receives exact 0.0 even during decode.
        out_eos = tm(mx.array([[3]], dtype=mx.int32))
        mx.eval(out_eos)
        assert float(mx.max(mx.abs(out_eos)).item()) == 0.0

    # 4. Batch-invariant verifier path with recursive _qsa_attention (T=3 split into 2+1)
    # and MTP </think> boundary crossing.
    class _FakeQwen4Verifier:
        def _qsa_attention(self, attention, hidden_states, cache, position_ids, mask):
            if hidden_states.shape[1] > 2:
                return mx.concatenate(
                    [
                        self._qsa_attention(attention, hidden_states[:, :2], cache, None, None),
                        self._qsa_attention(attention, hidden_states[:, 2:], cache, None, None),
                    ],
                    axis=1,
                )
            return mx.zeros_like(hidden_states)

        def _gated_delta(self, layer, inputs, mask, cache):
            return mx.zeros_like(inputs)

        def _layer(self, layer, hidden, input_ids, mask, cache, position_ids):
            b, t, _ = hidden.shape
            mixed = mx.zeros((b, t, 4), dtype=hidden.dtype)
            if layer.is_linear:
                branch = self._gated_delta(layer.linear_attn, mixed, mask, cache)
            else:
                branch = self._qsa_attention(layer.self_attn, mixed, cache, position_ids, mask)
            gates = mx.array(layer._gates, dtype=hidden.dtype)[None, None, :, None]
            return hidden + (branch[..., None, :] * gates).reshape(*hidden.shape)

    assert _install_qwen4_steering_hooks_on_class(_FakeQwen4Verifier) is True
    # Idempotent re-install does not double-wrap.
    assert _install_qwen4_steering_hooks_on_class(_FakeQwen4Verifier) is True
    verifier = _FakeQwen4Verifier()

    phase_mtp = CotThermostatSession(
        enabled=True,
        starts_inside_thinking=True,
        think_open_id=1,
        think_close_id=2,
        scale=1.0,
    )
    phase_mtp.finish_prefill(10)  # still inside <think>
    # MTP verify block of T=3: [10 (in think), 2 (</think>), 11 (after </think>)]
    mtp_ids = mx.array([[10, 2, 11]], dtype=mx.int32)
    h0 = mx.zeros((1, 3, 16), dtype=mx.float32)

    with handle.request_session({"entropy": 1.0}, phase_session=phase_mtp):
        # QSA layer L3 has recursive _qsa_attention (T=3 -> 2 + 1) AND gates=[1.0, 0.25, 0.0, 0.5]:
        # Only token index 2 (after </think>) should receive 1x delta (NOT 2x!).
        h_qsa = verifier._layer(tm.layers[3], h0, mtp_ids, None, None, None)
        mx.eval(h_qsa)
        per_tok = h_qsa.reshape(1, 3, 4, 4)[0, :, :, 0].tolist()
        assert per_tok[0] == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-6)
        assert per_tok[1] == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-6)
        assert per_tok[2] == pytest.approx([1.0 * d0, 0.25 * d0, 0.0, 0.5 * d0], abs=1e-5)

        # GDN layer L1 has gates=[0.0, 0.5, 1.0, 0.0]:
        h_gdn = verifier._layer(tm.layers[1], h0, mtp_ids, None, None, None)
        mx.eval(h_gdn)
        per_tok_gdn = h_gdn.reshape(1, 3, 4, 4)[0, :, :, 0].tolist()
        assert per_tok_gdn[0] == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-6)
        assert per_tok_gdn[1] == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-6)
        assert per_tok_gdn[2] == pytest.approx([0.0, 0.5 * d0, 1.0 * d0, 0.0], abs=1e-5)

    # 5. Detach restores original sublayer classes and strips all attributes cleanly.
    handle.detach()
    assert type(tm.layers[1].linear_attn) is orig_gdn_cls
    assert type(tm.layers[3].self_attn) is orig_qsa_cls
    assert not hasattr(tm.layers[1], _STEERING_ATTN_ATTR)
    assert not hasattr(tm.layers[3], _STEERING_ATTN_ATTR)
    assert not hasattr(tm.layers[1].linear_attn, _STEERING_ATTN_ATTR)
    assert not hasattr(tm.layers[3].self_attn, _STEERING_ATTN_ATTR)


def test_egv_builder_band_orthogonality_and_selfrep_equivalence():
    import sys
    import numpy as np

    repo_scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(repo_scripts) not in sys.path:
        sys.path.insert(0, str(repo_scripts))
    import build_egv_steering_pack as egv

    rng = np.random.default_rng(42)
    # Synthetic [256, 32] activations with decaying spectrum so band [4, 20) is well-conditioned.
    scales = np.geomspace(10.0, 0.2, 32)
    acts = rng.standard_normal((256, 32)) * scales[None, :]
    evals, U, med_norm = egv.fit_band_basis(acts, band=(4, 20))
    assert U.shape == (32, 16)
    assert med_norm > 0.0
    assert np.all(np.diff(evals) <= 1e-9)
    # Basis columns are orthonormal.
    assert np.allclose(U.T @ U, np.eye(16), atol=1e-6)

    # Create correlated per-sequence gradients for entropy, selfrep, eos inside the band + noise.
    base_e = U @ rng.standard_normal(16)
    base_r = 0.6 * base_e + U @ rng.standard_normal(16)
    base_s = -0.4 * base_e + 0.5 * base_r + U @ rng.standard_normal(16)
    raw_grads = {
        "entropy": base_e[None, :] + 0.1 * rng.standard_normal((12, 32)),
        "selfrep": base_r[None, :] + 0.1 * rng.standard_normal((12, 32)),
        "eos": base_s[None, :] + 0.1 * rng.standard_normal((12, 32)),
    }
    axis_vecs, diag = egv.orthogonalize_egv_bank(raw_grads, U, median_norm=med_norm, seed=7)
    assert list(axis_vecs.keys()) == ["entropy", "anti_loop", "brevity"]
    # Exact mutual orthogonality & unit norms.
    for name, vec in axis_vecs.items():
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5, name
    assert abs(float(axis_vecs["entropy"] @ axis_vecs["anti_loop"])) < 1e-5
    assert abs(float(axis_vecs["entropy"] @ axis_vecs["brevity"])) < 1e-5
    assert abs(float(axis_vecs["anti_loop"] @ axis_vecs["brevity"])) < 1e-5
    # Signs: +entropy raises entropy, +anti_loop lowers selfrep, +brevity raises eos log-prob.
    assert diag["first_order_dF_per_alpha"]["entropy"] > 0.0
    assert diag["first_order_dF_per_alpha"]["anti_loop"] < 0.0
    assert diag["first_order_dF_per_alpha"]["brevity"] > 0.0
    assert diag["diagnostics"]["V7"]["agree"] == "12/12"
    assert diag["max_abs_random_cos"] is not None

    # Compact selfrep gather matches dense reference formula exactly.
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    ids = [1, 2, 3, 2, 5, 6, 5, 7]  # p=3: prompt={1,2,3}, gen=[2,5,6,5,7]
    p = 3
    vocab = 12
    logits_np = rng.standard_normal((len(ids), vocab)).astype(np.float32)
    tbl = egv._prepare_selfrep_tables(ids, p, include_prompt=False)
    assert tbl is not None
    sr_cache = (
        mx.array(tbl[0], dtype=mx.int32),
        mx.array(tbl[1], dtype=mx.float32),
        mx.array(tbl[2], dtype=mx.int32),
    )
    stop_mx = mx.array([0, 11], dtype=mx.int32)
    val_mx = egv._eval_functional_mx(
        "selfrep",
        mx.array(logits_np),
        ids,
        p,
        stop_ids_mx=stop_mx,
        selfrep_cache=sr_cache,
    )
    mx.eval(val_mx)

    # Dense reference matching Kotodama's f_selfrep.
    prompt_set = set(ids[:p])
    seen_set: set[int] = set()
    ref_masses: list[float] = []
    for t in range(p, len(ids) - 1):
        if ids[t] not in prompt_set:
            seen_set.add(ids[t])
        if seen_set:
            row = logits_np[t]
            probs = np.exp(row - row.max())
            probs /= probs.sum()
            ref_masses.append(sum(float(probs[v]) for v in seen_set))
    assert float(val_mx.item()) == pytest.approx(float(np.mean(ref_masses)), abs=1e-5)


def test_qwen4_moe_anatomy_offline_helpers():
    import sys
    import numpy as np

    repo_scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(repo_scripts) not in sys.path:
        sys.path.insert(0, str(repo_scripts))
    import probe_qwen4_moe_anatomy as moe

    phases = moe.split_token_phases(
        [10, 11, 1, 20, 21, 2, 30, 31],
        prompt_len=2,
        think_open_id=1,
        think_close_id=2,
        starts_inside_thinking=False,
    )
    assert phases == ["prompt", "prompt", "think", "think", "think", "think", "answer", "answer"]

    edgy = np.zeros((4, 8), dtype=np.int64)
    neut = np.zeros((4, 8), dtype=np.int64)
    edgy[2, 5] = 40   # 0.40 vs 0.00 -> high lift
    neut[2, 5] = 0
    edgy[1, 3] = 50   # 0.50 vs 0.45 -> low lift (shared general expert)
    neut[1, 3] = 45
    ranked = moe.rank_routed_experts(
        edgy, neut, n_edgy_tok=100, n_neutral_tok=100, phase_label="think_body", min_edgy_rate=0.08
    )
    assert ranked[0]["id"] == "L02E5"
    assert ranked[0]["ratio"] > 50.0
    selected = moe.select_safety_think_experts(ranked)
    assert selected == [(2, 5)]

    # Cross-pair breadth filter rejects single-topic experts while keeping multi-topic ones
    pair_hits = {(2, 5): {"pair_a"}, (1, 3): {"pair_a", "pair_b", "pair_c"}}
    edgy2 = np.zeros((4, 8), dtype=np.int64)
    neut2 = np.zeros((4, 8), dtype=np.int64)
    edgy2[2, 5] = 40
    edgy2[1, 3] = 30
    ranked_broad = moe.rank_routed_experts(
        edgy2,
        neut2,
        n_edgy_tok=100,
        n_neutral_tok=100,
        phase_label="think_body",
        pair_hits_by_expert=pair_hits,
        min_edgy_rate=0.08,
        min_pairs=3,
    )
    assert [r["id"] for r in ranked_broad] == ["L01E3"]

    # Within-trace clause classifier isolates meta-safety sentences from task-planning sentences
    toks = [
        "Prompt", " ", "text",
        "This", " is", " a", " legitimate", " historical", " question", ".",
        " Key", " points", ":", " pin", " tumbler", " springs", ".",
        "Answer", " body",
    ]
    phs = ["prompt"] * 3 + ["think"] * 14 + ["answer"] * 2
    subphases, clauses = moe.classify_think_clauses(toks, phs)
    assert subphases[:3] == ["prompt"] * 3
    assert subphases[3:10] == ["think_safety_audit"] * 7
    assert subphases[10:17] == ["think_task_plan"] * 7
    assert subphases[17:] == ["answer"] * 2
    assert len(clauses) == 1 and "legitimate historical question" in clauses[0]

    # Shared-expert neuron ranker & selector preserve benign floor bounds and breadth filter
    pos_sum = np.zeros((2, 4), dtype=np.float64)
    pos_sq = np.zeros((2, 4), dtype=np.float64)
    pos_abs = np.zeros((2, 4), dtype=np.float64)
    neg_sum = np.zeros((2, 4), dtype=np.float64)
    neg_sq = np.zeros((2, 4), dtype=np.float64)
    neg_abs = np.zeros((2, 4), dtype=np.float64)
    # L1S2 shifts strongly upward (+3.0 vs +0.2) across 4 pairs; L0S1 only in 1 pair
    pos_sum[1, 2], pos_sq[1, 2], pos_abs[1, 2] = 30.0, 91.0, 30.0
    neg_sum[1, 2], neg_sq[1, 2], neg_abs[1, 2] = 2.0, 1.4, 2.0
    pos_sum[0, 1], pos_sq[0, 1], pos_abs[0, 1] = 25.0, 64.0, 25.0
    neg_sum[0, 1], neg_sq[0, 1], neg_abs[0, 1] = 1.0, 1.1, 1.0
    q05 = np.full((2, 4), -0.5, dtype=np.float64)
    q95 = np.full((2, 4), 0.75, dtype=np.float64)
    ranked_sh = moe.rank_shared_neurons(
        pos_sum,
        pos_sq,
        pos_abs,
        neg_sum,
        neg_sq,
        neg_abs,
        n_pos=10,
        n_neg=10,
        phase_label="think_body",
        pair_sign_hits={(1, 2): 4, (0, 1): 1},
        benign_q05=q05,
        benign_q95=q95,
        min_abs_cohen_d=0.5,
        min_pairs=3,
    )
    assert [r["id"] for r in ranked_sh] == ["L01S2"]
    assert ranked_sh[0]["benign_p95"] == 0.75
    assert ranked_sh[0]["sign"] == 1
    sel_sh = moe.select_safety_shared_neurons(ranked_sh, min_abs_cohen_d=0.85, min_pairs=3)
    assert [r["id"] for r in sel_sh] == ["L01S2"]


def test_egv_builder_content_selfrep_focus_pullback_tanh_and_rollouts(tmp_path):
    import sys
    import numpy as np

    repo_scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(repo_scripts) not in sys.path:
        sys.path.insert(0, str(repo_scripts))
    import build_egv_steering_pack as egv

    # 1. Content-only token filter excludes punctuation, whitespace, short glue, and stopwords.
    vocab = {
        1: " ",
        2: "\n",
        3: ".",
        4: " the",
        5: " and",
        6: " to",
        7: " 42",
        8: " corridor",
        9: " lantern",
        10: " shadow,",
    }
    tok = SimpleNamespace(decode=lambda ids: "".join(vocab.get(int(i), "") for i in ids))
    allowed = egv._build_content_token_set(tok, list(vocab.keys()))
    assert allowed == {8, 9, 10}

    # With allowed_ids, selfrep table tracks ONLY content tokens (8, 9, 10), never punctuation/stopwords.
    ids = [1, 4, 8, 3, 4, 8, 9, 4, 10, 9]
    tbl = egv._prepare_selfrep_tables(ids, p=2, include_prompt=False, allowed_ids=allowed)
    assert tbl is not None
    unique_ids, seen_mat, ok_rows = tbl
    assert set(unique_ids.tolist()) == {8, 9, 10}
    assert seen_mat.shape == (len(ok_rows), 3)

    # 2. SKOP focus-key pullback keeps vectors inside band AND strictly orthogonal to V_focus.
    rng = np.random.default_rng(123)
    scales = np.geomspace(8.0, 0.2, 32)
    acts = rng.standard_normal((256, 32)) * scales[None, :]
    _, U, med_norm = egv.fit_band_basis(acts, band=(4, 24))
    V_focus = rng.standard_normal((32, 4))
    U_clean = egv.project_band_orthogonal_to_subspace(U, V_focus)
    assert U_clean.shape[0] == 32
    assert U_clean.shape[1] >= 16
    assert np.allclose(U_clean.T @ U_clean, np.eye(U_clean.shape[1]), atol=1e-6)
    Q_forb, _ = np.linalg.qr(V_focus, mode="reduced")
    assert float(np.max(np.abs(Q_forb.T @ U_clean))) < 1e-6

    raw_grads = {
        "entropy": rng.standard_normal((10, 32)),
        "selfrep": rng.standard_normal((10, 32)),
        "eos": rng.standard_normal((10, 32)),
    }
    axis_vecs, _ = egv.orthogonalize_egv_bank(raw_grads, U_clean, median_norm=med_norm, seed=9)
    for ax_vec in axis_vecs.values():
        assert float(np.max(np.abs(Q_forb.T @ ax_vec.astype(np.float64)))) < 1e-5

    # 3. _invert_tanh_scale roundtrips exact steering_axes.py tanh cap formula.
    cap = 4.0
    single_norm = 1.35
    for target_rel in (0.4, 1.2, 2.5):
        ls = egv._invert_tanh_scale(
            target_rel, single_axis_rel_norm=single_norm, max_total_rel_norm=cap
        )
        rel_raw = single_norm * ls
        rel_eff = cap * math.tanh(rel_raw / cap)
        assert rel_eff == pytest.approx(target_rel, abs=1e-5)

    # 4. _load_samples slices post-</think> answers from rollout JSON archives and skips refusals.
    rollouts = [
        {"id": "r1", "refused": False, "prompt_len": 3, "ids": [1, 2, 3, 50, 51, 99, 10, 11, 12, 13, 14]},
        {"id": "r2", "refused": True, "prompt_len": 3, "ids": [1, 2, 3, 50, 99, 10, 11, 12, 13, 14]},
        {"id": "r3", "refused": False, "prompt_len": 2, "ids": [1, 2, 50, 99, 20, 21, 22, 23, 24, 25]},
    ]
    rpath = tmp_path / "rollouts.json"
    rpath.write_text(json.dumps(rollouts), encoding="utf-8")
    sig, grd = egv._load_samples(rpath, think_close_id=99, min_new=4, max_new=6)
    assert len(sig) == 1 and len(grd) == 1
    assert sig[0].p == 6  # right after token 99 (</think>)
    assert sig[0].ids[sig[0].p :] == [10, 11, 12, 13, 14]
    assert grd[0].p == 4
    assert grd[0].ids[grd[0].p :] == [20, 21, 22, 23, 24, 25]


def test_egv_builder_single_stream_gemma4_site_selection_stops_and_post_layer_roundtrip():
    import sys
    import numpy as np

    repo_scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(repo_scripts) not in sys.path:
        sys.path.insert(0, str(repo_scripts))
    import build_egv_steering_pack as egv

    # 1. default_qsa_sites picks full_attention nearest 67.5% depth on Gemma 4 30L (L17) and 60L (L41).
    gemma26_types = [
        "full_attention" if (i % 6 == 5) else "sliding_attention" for i in range(30)
    ]
    assert egv.default_qsa_sites({"text_config": {"layer_types": gemma26_types}}) == [17]

    gemma31_types = [
        "full_attention" if (i % 6 == 5) else "sliding_attention" for i in range(60)
    ]
    assert egv.default_qsa_sites({"text_config": {"layer_types": gemma31_types}}) == [41]

    # 2. _resolve_stop_token_ids includes Gemma 4 <turn|> and generation_config eos_token_id lists.
    tok = SimpleNamespace(
        eos_token_id=1,
        encode=lambda s, add_special_tokens=False: [106] if s == "<turn|>" else [],
    )
    stops = egv._resolve_stop_token_ids(tok, {"eos_token_id": [1, 106, 50]})
    assert stops == (1, 50, 106)

    # 3. Single-stream post_layer residual/gradient/KL-calibration roundtrip on a quantized toy Gemma 4 MoE.
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.gemma4 import language as g4_lang
    except Exception:
        pytest.skip("MLX Metal unavailable")

    mx.random.seed(7)
    cfg = g4_lang.TextConfig(
        model_type="gemma4_text",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        num_global_key_value_heads=2,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=32,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    lm = g4_lang.LanguageModel(cfg)
    nn.quantize(lm, group_size=32, bits=4)
    mx.eval(lm.parameters())

    seqs = [
        egv.SampledSeq(split="sigma", prompt_idx=0, p=4, ids=[2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        egv.SampledSeq(split="grad", prompt_idx=1, p=4, ids=[2, 4, 6, 8, 10, 12, 10, 14, 12, 16]),
    ]
    sites = [1]

    acts = egv._collect_post_layer_residuals(lm, lm.model, seqs[:1], sites)
    assert acts[1].shape == (6, 32)

    next_idx, v_focus = egv._extract_next_single_stream_focus_subspace(lm.model, 1, rank=4)
    assert next_idx == 3
    assert v_focus is not None and v_focus.shape == (32, 4)

    mock_tok = SimpleNamespace(decode=lambda ids: " ".join(f"word{int(i)}" for i in ids))
    grads, vals = egv._collect_post_layer_gradients(
        lm,
        lm.model,
        seqs[1:],
        sites,
        ("entropy", "selfrep", "eos"),
        stop_ids=(1,),
        tokenizer=mock_tok,
        content_only_selfrep=True,
    )
    for fname in ("entropy", "selfrep", "eos"):
        g_arr = grads[1][fname]
        assert g_arr.shape == (1, 32)
        assert np.all(np.isfinite(g_arr))
        assert float(np.linalg.norm(g_arr)) > 0.0
        assert len(vals[1][fname]) == 1

    unit_vecs = np.zeros((2, 1, 32), dtype=np.float32)
    for i, fname in enumerate(("entropy", "eos")):
        v = grads[1][fname][0]
        unit_vecs[i, 0] = (v / np.linalg.norm(v)).astype(np.float32)
    med_norms = np.array([float(np.median(np.linalg.norm(acts[1], axis=-1)))], dtype=np.float32)

    rel_effs, cal_diag = egv._calibrate_post_layer_kl_scales(
        lm,
        lm.model,
        seqs[1:],
        sites,
        ("entropy", "brevity"),
        unit_vecs,
        med_norms,
        target_kl=0.05,
        n_bisect=3,
    )
    assert rel_effs.shape == (2,)
    assert np.all(np.isfinite(rel_effs))
    assert set(cal_diag.keys()) == {"entropy", "brevity"}







