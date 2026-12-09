"""Unit tests for GenerationGate.try_acquire and MLX MetalKeepAlive."""

from __future__ import annotations

import threading
import time

import pytest

from heylook_llm.providers.common.generation_gate import GenerationGate
from heylook_llm.providers.common.metal_keep_alive import (
    DEFAULT_MLX_METAL_KEEP_ALIVE_S,
    MLX_METAL_KEEP_ALIVE_ENV,
    MetalKeepAlive,
)


@pytest.mark.unit
def test_generation_gate_try_acquire_never_blocks_and_respects_busy():
    gate = GenerationGate(max_waiting=4)
    assert gate.try_acquire() is True
    assert gate.busy is True
    # Already held -> non-blocking try_acquire fails immediately
    assert gate.try_acquire() is False
    gate.release()
    assert gate.busy is False
    assert gate.try_acquire() is True
    gate.release()


@pytest.mark.unit
def test_metal_keep_alive_choice_default_override_disable_and_invalid():
    val, reason, is_override = MetalKeepAlive.choice({})
    assert val == str(DEFAULT_MLX_METAL_KEEP_ALIVE_S)
    assert is_override is False
    assert "zero wakeups" in reason

    val, _, is_override = MetalKeepAlive.choice({MLX_METAL_KEEP_ALIVE_ENV: "45"})
    assert val == "45"
    assert is_override is True

    val, reason, is_override = MetalKeepAlive.choice({MLX_METAL_KEEP_ALIVE_ENV: "0"})
    assert val == "0"
    assert is_override is True
    assert "disables" in reason

    val, reason, is_override = MetalKeepAlive.choice({MLX_METAL_KEEP_ALIVE_ENV: "bogus"})
    assert val == str(DEFAULT_MLX_METAL_KEEP_ALIVE_S)
    assert is_override is False
    assert "invalid" in reason


@pytest.mark.unit
def test_metal_keep_alive_pulses_skips_when_busy_and_stops_on_unregister():
    gate = GenerationGate(max_waiting=4)
    pulsed = threading.Event()
    pulse_count = 0

    def _pulse():
        nonlocal pulse_count
        pulse_count += 1
        pulsed.set()

    ka = MetalKeepAlive(
        interval_s=0.05,
        pulse_fn=_pulse,
        metal_available_fn=lambda: True,
        environ={MLX_METAL_KEEP_ALIVE_ENV: "10"},
    )
    try:
        # Touch before any model registered is a no-op
        assert ka.touch(gate) is False

        ka.register_model()
        assert ka.touch(gate) is True
        assert pulsed.wait(timeout=1.0), "expected at least one keep-alive pulse"
        assert pulse_count >= 1

        # Hold the gate busy -> keep-alive skips without contending
        gate.acquire()
        before = pulse_count
        time.sleep(0.14)
        assert pulse_count == before
        assert ka.skipped_busy >= 1
        gate.release()

        # Unregistering stops pulses cleanly and drains any active pulse
        ka.unregister_model(wait=True)
        stopped_at = pulse_count
        time.sleep(0.14)
        assert pulse_count == stopped_at
    finally:
        ka.stop_for_tests()


@pytest.mark.unit
def test_metal_keep_alive_disabled_when_env_zero_or_no_metal():
    gate = GenerationGate(max_waiting=4)
    ka_zero = MetalKeepAlive(
        interval_s=0.05,
        pulse_fn=lambda: None,
        metal_available_fn=lambda: True,
        environ={MLX_METAL_KEEP_ALIVE_ENV: "0"},
    )
    ka_zero.register_model()
    assert ka_zero.touch(gate) is False

    ka_nom = MetalKeepAlive(
        interval_s=0.05,
        pulse_fn=lambda: None,
        metal_available_fn=lambda: False,
        environ={MLX_METAL_KEEP_ALIVE_ENV: "60"},
    )
    ka_nom.register_model()
    assert ka_nom.touch(gate) is False


@pytest.mark.unit
def test_mlx_describe_surfaces_metal_keep_alive_setting(monkeypatch):
    from heylook_llm.config import MLXModelConfig
    from heylook_llm.providers import mlx_describe

    monkeypatch.setenv(MLX_METAL_KEEP_ALIVE_ENV, "75")
    cfg_obj = MLXModelConfig(model_path="/nonexistent/model")
    desc = mlx_describe.describe_static(
        "test-model", cfg_obj.model_dump(), cfg_obj, written=False, derived={}
    )
    s = desc.settings["metal_keep_alive"]
    assert s.value == "75"
    assert s.auto == str(DEFAULT_MLX_METAL_KEEP_ALIVE_S)
    assert s.provenance == "derived"
