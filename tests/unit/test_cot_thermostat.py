"""Unit tests for floor-safe MLX Chain-of-Thought activation thermostats."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


class _IdentityLayer:
    def __call__(self, x, *args, **kwargs):
        return x


class _FakeHCMixer:
    def __init__(self, hc_count: int, hidden_size: int):
        self.hc_count = hc_count
        self.hidden_size = hidden_size

    def __call__(self, x):
        # Mean across hyper-connection streams: [B, T, hc*D] -> [B, T, D]
        import mlx.core as mx

        b, t, _ = x.shape
        return mx.mean(x.reshape(b, t, self.hc_count, self.hidden_size), axis=-2)


def _make_fake_model(
    *,
    model_type: str = "qwen4_moe",
    n_layers: int = 4,
    hidden_size: int = 4,
    hc_count: int = 1,
):
    layers = [_IdentityLayer() for _ in range(n_layers)]
    args = SimpleNamespace(hidden_size=hidden_size, hc_count=hc_count)
    text_model = SimpleNamespace(
        args=args,
        layers=layers,
        hyper_connection_mixer=_FakeHCMixer(hc_count, hidden_size) if hc_count > 1 else None,
    )
    lm = SimpleNamespace(
        args=args,
        config=SimpleNamespace(model_type=model_type, hidden_size=hidden_size),
        model=text_model,
    )
    return SimpleNamespace(
        config=SimpleNamespace(model_type=model_type, hidden_size=hidden_size),
        language_model=lm,
    )


def _save_thermostat_pack(
    mx,
    path,
    *,
    layers: list[int],
    layers_config: dict[str, dict[str, float]],
    vectors: dict[str, object],
    fmt: str = "heylook_cot_thermostat_v1",
    model_type: str = "qwen4_moe",
):
    meta_json = {
        "format": fmt,
        "model_type": model_type,
        "layers": layers,
        "layers_config": layers_config,
        "description": "test thermostat",
    }
    mx.save_safetensors(
        str(path),
        vectors,
        metadata={
            "format": fmt,
            "base_model_type": model_type,
            "description": "test thermostat",
            "thermostat_json": json.dumps(meta_json),
        },
    )


def test_cot_thermostat_deadzone_ramp_and_floor_clamp_single_stream(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.cot_thermostat import prepare_cot_thermostat

    model = _make_fake_model(n_layers=3, hidden_size=4, hc_count=1)
    pack = tmp_path / "ct.safetensors"
    _save_thermostat_pack(
        mx,
        pack,
        layers=[1],
        layers_config={
            "1": {"p05": -2.0, "med_b": 0.0, "p95": 4.0, "width": 2.0, "alpha": 0.5}
        },
        vectors={"layer.1.dir": mx.array([2.0, 0.0, 0.0, 0.0], dtype=mx.float32)},
    )

    handle = prepare_cot_thermostat(model, pack, scale=1.0)
    assert handle.report.filename == "ct.safetensors"
    assert handle.report.layer_indices == (1,)
    assert handle.report.scale == 1.0

    layer1 = model.language_model.model.layers[1]

    # Outside any active session: exact 0.0 bypass.
    x_high = mx.array([[[10.0, 1.0, -1.0, 0.5]]], dtype=mx.float32)
    out_no_sess = layer1(x_high)
    assert float(mx.max(mx.abs(out_no_sess - x_high)).item()) == 0.0

    with handle.request_session(enabled=True, starts_inside_thinking=True, think_close_id=99):
        # Deadzone: proj = 3.5 <= p95 (4.0) -> g_t == 0 -> bit-exact untouched.
        x_dead = mx.array([[[3.5, 2.0, -3.0, 1.0]]], dtype=mx.float32)
        out_dead = layer1(x_dead)
        assert float(mx.max(mx.abs(out_dead - x_dead)).item()) == 0.0

        # Active ramp: proj = 5.0 -> g_t = (5 - 4) / 2 = 0.5
        # raw_step = 1.0 * 0.5 * 0.5 * (5.0 - 0.0) = 1.25 -> new proj = 3.75 (>= p05=-2.0)
        x_mid = mx.array([[[5.0, 2.0, -3.0, 1.0]]], dtype=mx.float32)
        out_mid = layer1(x_mid)
        assert float(out_mid[0, 0, 0].item()) == pytest.approx(3.75, abs=1e-5)
        assert float(out_mid[0, 0, 1].item()) == pytest.approx(2.0, abs=1e-5)

        # Extreme scale clamp: post-edit projection must NEVER drop below p05 (-2.0).
        handle.set_scale(50.0)
        out_clamped = layer1(x_high)
        assert float(out_clamped[0, 0, 0].item()) == pytest.approx(-2.0, abs=1e-5)

        # Scale 0.0 restores exact stock pass.
        handle.set_scale(0.0)
        out_zero = layer1(x_high)
        assert float(mx.max(mx.abs(out_zero - x_high)).item()) == 0.0

    handle.detach()
    assert type(layer1) is _IdentityLayer


def test_cot_thermostat_qwen4_hyper_connection_4stream(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.cot_thermostat import prepare_cot_thermostat

    model = _make_fake_model(n_layers=3, hidden_size=4, hc_count=4)
    pack = tmp_path / "ct_hc.safetensors"
    _save_thermostat_pack(
        mx,
        pack,
        layers=[2],
        layers_config={
            "2": {"p05": -1.0, "med_b": 0.0, "p95": 2.0, "width": 2.0, "alpha": 0.5}
        },
        vectors={"safety.L2.dir": mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32)},
    )

    handle = prepare_cot_thermostat(model, pack, scale=1.0)
    layer2 = model.language_model.model.layers[2]

    # 4 streams tiled: mixed proj = 6.0 -> g_t = 1.0 -> step = 0.5 * 6.0 = 3.0 -> new mixed proj = 3.0
    base_stream = mx.array([[[6.0, 1.0, 0.0, -2.0]]], dtype=mx.float32)
    x_hc = mx.tile(base_stream, (1, 1, 4))
    with handle.request_session(enabled=True, starts_inside_thinking=True, think_close_id=99):
        out_hc = layer2(x_hc)
    assert out_hc.shape == (1, 1, 16)
    mixed_after = model.language_model.model.hyper_connection_mixer(out_hc)
    assert float(mixed_after[0, 0, 0].item()) == pytest.approx(3.0, abs=1e-5)
    assert float(mixed_after[0, 0, 1].item()) == pytest.approx(1.0, abs=1e-5)


def test_cot_thermostat_phase_gating_and_mtp_verify_mask(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.cot_thermostat import prepare_cot_thermostat

    model = _make_fake_model(n_layers=2, hidden_size=4, hc_count=1)
    pack = tmp_path / "ct_phase.safetensors"
    _save_thermostat_pack(
        mx,
        pack,
        layers=[0],
        layers_config={
            "0": {"p05": -1.0, "med_b": 0.0, "p95": 2.0, "width": 1.0, "alpha": 0.5}
        },
        vectors={"layer.0.dir": mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32)},
    )
    handle = prepare_cot_thermostat(model, pack, scale=1.0)
    layer0 = model.language_model.model.layers[0]

    # Disabled thinking -> exact 0.0 bypass.
    x1 = mx.array([[[6.0, 0.0, 0.0, 0.0]]], dtype=mx.float32)
    with handle.request_session(enabled=False, starts_inside_thinking=False, think_close_id=99):
        assert float(mx.max(mx.abs(layer0(x1) - x1)).item()) == 0.0

    # Active thinking -> prefill ignores prior-turn </think> tokens, decode/MTP masks at </think>.
    x4 = mx.tile(x1, (1, 4, 1))
    ids_with_close = mx.array([[10, 20, 99, 30]], dtype=mx.int32)
    with handle.request_session(
        enabled=True, starts_inside_thinking=True, think_open_id=98, think_close_id=99
    ) as sess:
        # Prefill: all 4 positions active (prior-turn </think> does not kill turn 2 prefill).
        out_prefill = layer0(x4, ids_with_close)
        for pos in range(4):
            assert float(out_prefill[0, pos, 0].item()) == pytest.approx(3.0, abs=1e-5)

        # Enter decode: MTP verify block [10, 20, </think>=99, 30].
        sess.finish_prefill(10)
        out_verify = layer0(x4, ids_with_close)
        assert float(out_verify[0, 0, 0].item()) == pytest.approx(3.0, abs=1e-5)
        assert float(out_verify[0, 1, 0].item()) == pytest.approx(3.0, abs=1e-5)
        assert float(out_verify[0, 2, 0].item()) == pytest.approx(6.0, abs=1e-5)
        assert float(out_verify[0, 3, 0].item()) == pytest.approx(6.0, abs=1e-5)

        # Once </think> is committed, in_thinking becomes False -> 0.0 bypass for all visible tokens.
        sess.observe_tokens([20, 99, 30])
        assert not sess.in_thinking
        assert not handle.should_apply()
        assert float(mx.max(mx.abs(layer0(x1) - x1)).item()) == 0.0


def test_cot_thermostat_fail_closed_validation(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.cot_thermostat import prepare_cot_thermostat

    model = _make_fake_model(model_type="qwen4_moe", n_layers=3, hidden_size=4)
    good_cfg = {"1": {"p05": -1.0, "med_b": 0.0, "p95": 2.0, "width": 1.0, "alpha": 0.2}}
    good_vec = {"layer.1.dir": mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32)}

    # Bad format
    p_fmt = tmp_path / "bad_fmt.safetensors"
    _save_thermostat_pack(mx, p_fmt, layers=[1], layers_config=good_cfg, vectors=good_vec, fmt="bad_v0")
    with pytest.raises(ValueError, match="unsupported format"):
        prepare_cot_thermostat(model, p_fmt)

    # Wrong model_type
    p_mt = tmp_path / "bad_mt.safetensors"
    _save_thermostat_pack(mx, p_mt, layers=[1], layers_config=good_cfg, vectors=good_vec, model_type="gemma4")
    with pytest.raises(ValueError, match="base_model_type"):
        prepare_cot_thermostat(model, p_mt)

    # Layer out of range
    p_layer = tmp_path / "bad_layer.safetensors"
    _save_thermostat_pack(
        mx,
        p_layer,
        layers=[9],
        layers_config={"9": good_cfg["1"]},
        vectors={"layer.9.dir": good_vec["layer.1.dir"]},
    )
    with pytest.raises(ValueError, match="out of range"):
        prepare_cot_thermostat(model, p_layer)

    # Hidden width mismatch
    p_dim = tmp_path / "bad_dim.safetensors"
    _save_thermostat_pack(
        mx,
        p_dim,
        layers=[1],
        layers_config=good_cfg,
        vectors={"layer.1.dir": mx.ones((8,), dtype=mx.float32)},
    )
    with pytest.raises(ValueError, match="width mismatch"):
        prepare_cot_thermostat(model, p_dim)

    # Inverted bounds (p05 > med_b)
    p_bounds = tmp_path / "bad_bounds.safetensors"
    _save_thermostat_pack(
        mx,
        p_bounds,
        layers=[1],
        layers_config={"1": {"p05": 5.0, "med_b": 0.0, "p95": 2.0, "width": 1.0, "alpha": 0.2}},
        vectors=good_vec,
    )
    with pytest.raises(ValueError, match="p05 <= med_b <= p95"):
        prepare_cot_thermostat(model, p_bounds)


def test_cot_thermostat_salt_mixing(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.cot_thermostat import (
        mix_thermostat_salt,
        prepare_cot_thermostat,
    )

    model = _make_fake_model(n_layers=2, hidden_size=4)
    pack = tmp_path / "salt.safetensors"
    _save_thermostat_pack(
        mx,
        pack,
        layers=[0],
        layers_config={"0": {"p05": -1.0, "med_b": 0.0, "p95": 2.0, "width": 1.0, "alpha": 0.2}},
        vectors={"layer.0.dir": mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32)},
    )
    handle = prepare_cot_thermostat(model, pack, scale=1.0)

    with handle.request_session(enabled=False, starts_inside_thinking=False) as s_off:
        assert mix_thermostat_salt(42, handle, s_off) == 42

    with handle.request_session(enabled=True, starts_inside_thinking=True) as s_on:
        salted_1 = mix_thermostat_salt(42, handle, s_on)
        assert salted_1 != 42
        assert mix_thermostat_salt(42, handle, s_on) == salted_1

    handle.set_scale(0.5)
    with handle.request_session(enabled=True, starts_inside_thinking=True) as s_half:
        salted_half = mix_thermostat_salt(42, handle, s_half)
        assert salted_half != 42
        assert salted_half != salted_1

    handle.set_scale(0.0)
    with handle.request_session(enabled=True, starts_inside_thinking=True) as s_zero:
        assert mix_thermostat_salt(42, handle, s_zero) == 42


def test_cot_thermostat_config_fields_effect_classes():
    from heylook_llm.config import (
        EFFECT_APPLIES_LIVE,
        EFFECT_REQUIRES_RELOAD,
        MLXModelConfig,
        field_effect,
    )
    from heylook_llm.model_service import reload_required_for

    assert field_effect(MLXModelConfig.model_fields["cot_thermostat_path"]) == EFFECT_REQUIRES_RELOAD
    assert field_effect(MLXModelConfig.model_fields["cot_thermostat_scale"]) == EFFECT_APPLIES_LIVE
    assert "cot_thermostat_path" in reload_required_for("mlx")
    assert "cot_thermostat_scale" not in reload_required_for("mlx")


def test_cot_thermostat_provider_live_scale_and_fact(tmp_path):
    mx = pytest.importorskip("mlx.core")
    import threading
    from heylook_llm.providers.common.cot_thermostat import prepare_cot_thermostat
    from heylook_llm.providers.mlx_provider import MLXProvider

    model = _make_fake_model(n_layers=3, hidden_size=4)
    pack = tmp_path / "live_ct.safetensors"
    _save_thermostat_pack(
        mx,
        pack,
        layers=[1, 2],
        layers_config={
            "1": {"p05": -1.0, "med_b": 0.0, "p95": 2.0, "width": 1.0, "alpha": 0.2},
            "2": {"p05": -1.0, "med_b": 0.0, "p95": 2.0, "width": 1.0, "alpha": 0.2},
        },
        vectors={
            "layer.1.dir": mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32),
            "layer.2.dir": mx.array([0.0, 1.0, 0.0, 0.0], dtype=mx.float32),
        },
    )
    handle = prepare_cot_thermostat(model, pack, scale=1.0)

    cleared = []

    class _DummyGate:
        def acquire(self):
            pass

        def release(self):
            pass

    provider = MLXProvider.__new__(MLXProvider)
    provider.model_id = "test-model"
    provider._active_lock = threading.Lock()
    provider._active_generations = 0
    provider._strategies = {}
    provider._gen_gate = _DummyGate()
    provider._cot_thermostat_handle = handle
    provider._cot_thermostat_report = handle.report
    provider.clear_cache = lambda: cleared.append(True) or True
    provider.unload = lambda *args, **kwargs: None

    # Same scale is a no-op (no cache clear).
    rep_same = provider.set_cot_thermostat_scale(1.0)
    assert rep_same.scale == 1.0
    assert cleared == []

    # Dialing live to 0.0 updates report and clears cache.
    rep_off = provider.set_cot_thermostat_scale(0.0)
    assert rep_off.scale == 0.0
    assert provider._cot_thermostat_report.scale == 0.0
    assert handle.scale == 0.0
    assert cleared == [True]

    # Dialing back up to 0.5 updates report and clears cache.
    rep_half = provider.set_cot_thermostat_scale(0.5)
    assert rep_half.scale == 0.5
    assert handle.scale == 0.5
    assert cleared == [True, True]


def test_cot_thermostat_session_from_criteria_phase_tracking(tmp_path):
    """Verify CotThermostatHandle.session_from_criteria wires criteria cleanly without AttributeError."""
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.cot_thermostat import prepare_cot_thermostat

    model = _make_fake_model(n_layers=2, hidden_size=4, hc_count=1)
    pack = tmp_path / "ct_criteria.safetensors"
    _save_thermostat_pack(
        mx,
        pack,
        layers=[0],
        layers_config={
            "0": {"p05": -1.0, "med_b": 0.0, "p95": 2.0, "width": 1.0, "alpha": 0.5}
        },
        vectors={"layer.0.dir": mx.array([1.0, 0.0, 0.0, 0.0], dtype=mx.float32)},
    )
    handle = prepare_cot_thermostat(model, pack, scale=1.0)
    layer0 = model.language_model.model.layers[0]
    x = mx.array([[[6.0, 0.0, 0.0, 0.0]]], dtype=mx.float32)

    # 1. criteria=None -> disabled passthrough
    with handle.session_from_criteria(None) as sess:
        assert not sess.enabled
        assert not sess.in_thinking
        assert float(mx.max(mx.abs(layer0(x) - x)).item()) == 0.0

    # 2. enable_thinking=False (even if in_thinking=True on criteria) -> disabled passthrough
    crit_off = SimpleNamespace(
        enable_thinking=False,
        in_thinking=True,
        thinking_start_token_id=98,
        thinking_end_token_id=99,
    )
    with handle.session_from_criteria(crit_off) as sess:
        assert not sess.enabled
        assert not sess.in_thinking
        assert float(mx.max(mx.abs(layer0(x) - x)).item()) == 0.0

    # 3. Pre-opened <think> (in_thinking=True) -> active until thinking_end_token_id
    crit_open = SimpleNamespace(
        enable_thinking=True,
        in_thinking=True,
        thinking_start_token_id=98,
        thinking_end_token_id=99,
    )
    with handle.session_from_criteria(crit_open) as sess:
        assert sess.enabled and sess.in_thinking and sess.active_in_prefill
        assert float(layer0(x)[0, 0, 0].item()) == pytest.approx(3.0, abs=1e-5)
        sess.finish_prefill(99)
        assert not sess.in_thinking
        assert float(layer0(x)[0, 0, 0].item()) == pytest.approx(6.0, abs=1e-5)

    # 4. Closed start (in_thinking=False) -> opens on 98, closes on 99
    crit_deferred = SimpleNamespace(
        enable_thinking=True,
        in_thinking=False,
        thinking_start_token_id=98,
        thinking_end_token_id=99,
    )
    with handle.session_from_criteria(crit_deferred) as sess:
        assert sess.enabled and not sess.in_thinking and not sess.active_in_prefill
        assert float(layer0(x)[0, 0, 0].item()) == pytest.approx(6.0, abs=1e-5)
        sess.finish_prefill(98)
        assert sess.in_thinking
        assert float(layer0(x)[0, 0, 0].item()) == pytest.approx(3.0, abs=1e-5)
        sess.observe_token(99)
        assert not sess.in_thinking
        assert float(layer0(x)[0, 0, 0].item()) == pytest.approx(6.0, abs=1e-5)


