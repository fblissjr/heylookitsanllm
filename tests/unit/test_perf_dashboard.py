"""Unit tests for live-status heartbeats (scripts/_inproc.py) and
scripts/perf_dashboard.py HTTP API, verdict derivation, and path safety."""
from __future__ import annotations

import importlib.util
import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_{name}", _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_inproc = _load_script("_inproc")
perf_dashboard = _load_script("perf_dashboard")


@pytest.mark.unit
def test_live_status_atomic_write_and_pid_liveness(tmp_path):
    assert _inproc.read_live_status(tmp_path) is None

    _inproc.write_live_status(
        {"job": "perf_ab", "status": "running", "model": "qwen4", "phase": "short:1"},
        perf_dir=tmp_path,
    )
    live = _inproc.read_live_status(tmp_path)
    assert live is not None
    assert live["job"] == "perf_ab"
    assert live["phase"] == "short:1"
    assert live["pid"] == os.getpid()
    assert live["alive"] is True
    assert isinstance(live["updated_at"], float)

    # Dead PID is faithfully marked alive=False.
    _inproc.write_live_status(
        {"job": "perf_ab", "status": "running", "pid": 999_999_999},
        perf_dir=tmp_path,
    )
    stale = _inproc.read_live_status(tmp_path)
    assert stale is not None
    assert stale["alive"] is False


@pytest.mark.unit
def test_perf_dashboard_http_api_verdicts_and_path_traversal_guard(tmp_path):
    # Seed one A/B record, one profile record, and a live heartbeat.
    def _ab_run(tps_vals, hist):
        return {
            "round": 0,
            "load_s": 2.0,
            "bindings": {
                "draft_block_size": 4,
                "module_stamps": {"_heylook_hc_verify_rows": {"4": 81}},
                "patches": ["QSAKVCache.trim=qwen4_qsa_trim_preserve_v1"],
            },
            "foreign_start": [],
            "foreign_end": [],
            "idle_gpu_util": 0,
            "samples": [
                {"t": 0.0, "phase": "load", "footprint_gb": 40.0, "mlx_active_gb": 38.0, "mlx_peak_gb": 39.0, "gpu_util": 5},
                {"t": 5.0, "phase": "short:1", "footprint_gb": 42.0, "mlx_active_gb": 40.0, "mlx_peak_gb": 41.0, "gpu_util": 95},
            ],
            "requests": [
                {
                    "warmup": False,
                    "workload": "short",
                    "ttft_s": 0.2,
                    "decode_tps": d,
                    "spec_accept_rate": 0.6,
                    "spec_draft_accept_rate": 0.5,
                    "spec_tokens_per_round": 2.5,
                    "spec_accept_hist": hist,
                }
                for d in tps_vals
            ],
        }

    ab_record = {
        "model": "Qwen4-35B-A3B-MLX-8bit",
        "workloads": "short",
        "rounds": 1,
        "reps": 3,
        "gpu_max": 20,
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "enable_thinking": False},
        "arms": {
            "base": {"dirty": False, "runs": [_ab_run([50.0, 51.0, 50.5], {"0": 2, "1": 3})]},
            "new": {"dirty": False, "runs": [_ab_run([62.0, 63.0, 62.5], {"0": 1, "1": 2, "2": 2})]},
        },
    }
    ab_file = tmp_path / "ab_Qwen4_20261206-120000.json"
    ab_file.write_text(json.dumps(ab_record))

    prof_record = {
        "model": "Qwen4-35B-A3B-MLX-8bit",
        "load_s": 3.1,
        "bindings": {"model_class": "Model", "draft_block_size": 4, "patches": ["p1"]},
        "pass1": {
            "thinking_on": {
                "decode_tps": 58.2,
                "ttft_s": 0.15,
                "spec_accept_hist": {"0": 4, "1": 12, "2": 8},
            }
        },
        "pass2": {
            "profile_steps": 32,
            "spec_phases": {"rounds": 10, "ms_per_round": 25.0, "phases": {}},
            "modules": [
                {"phase": "decode", "class_name": "Router", "pattern": "router", "calls": 40, "self_ms": 12.0, "self_ms_per_call": 0.3, "inclusive_ms": 12.0}
            ],
        },
    }
    prof_file = tmp_path / "profile_Qwen4_20261206-120100.json"
    prof_file.write_text(json.dumps(prof_record))

    outside = tmp_path.parent / "secret_outside.json"
    outside.write_text('{"secret": true}')
    escaped_link = tmp_path / "ab_escape.json"
    escaped_link.symlink_to(outside)

    _inproc.write_live_status(
        {"job": "perf_ab", "status": "running", "model": "Qwen4-35B-A3B-MLX-8bit", "record_file": ab_file.name},
        perf_dir=tmp_path,
    )

    server = perf_dashboard.make_server(tmp_path, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    try:
        # 1. HTML index includes Modern Web Guidance dark-mode & sortable-table primitives.
        with urllib.request.urlopen(f"{base_url}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert '<meta name="color-scheme" content="light dark">' in html
            assert 'command="--sort"' in html
            assert 'aria-description="Sortable"' in html

        # 2. /api/runs lists both files and live status.
        with urllib.request.urlopen(f"{base_url}/api/runs") as resp:
            runs_data = json.loads(resp.read().decode("utf-8"))
        assert runs_data["live"]["alive"] is True
        by_name = {r["filename"]: r for r in runs_data["runs"]}
        assert ab_file.name in by_name
        assert by_name[ab_file.name]["summary"]["overall"] == "free lunch"
        assert prof_file.name in by_name
        assert by_name[prof_file.name]["kind"] == "profile"

        # 3. /api/run/<ab> attaches server-computed verdicts & histograms derived from perf_ab.
        with urllib.request.urlopen(f"{base_url}/api/run/{ab_file.name}") as resp:
            ab_resp = json.loads(resp.read().decode("utf-8"))
        comp = ab_resp["computed"]
        assert comp["overall"] == "free lunch"
        assert comp["non_default_sampling"] == {"top_k": 20}
        assert comp["arm_bindings"]["new"]["draft_block_size"] == 4
        assert comp["spec_hists"][0]["arms"]["new"] == {"0": 3, "1": 6, "2": 6}

        # 4. /api/run/<profile> returns Pass 0/1/2 cleanly.
        with urllib.request.urlopen(f"{base_url}/api/run/{prof_file.name}") as resp:
            prof_resp = json.loads(resp.read().decode("utf-8"))
        assert prof_resp["pass1"]["thinking_on"]["decode_tps"] == pytest.approx(58.2)
        assert prof_resp["pass2"]["modules"][0]["class_name"] == "Router"

        # 5. /api/live returns live + host.
        with urllib.request.urlopen(f"{base_url}/api/live") as resp:
            live_resp = json.loads(resp.read().decode("utf-8"))
        assert "live" in live_resp and "host" in live_resp

        # 6. Path traversal and escaping symlinks are rejected.
        for bad in ("..%2Fsecret_outside.json", ".live_status.json", "ab_escape.json"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{base_url}/api/run/{bad}")
            assert exc_info.value.code in (400, 404)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        outside.unlink(missing_ok=True)
