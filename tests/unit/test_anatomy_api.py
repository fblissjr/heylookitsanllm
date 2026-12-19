"""Unit tests for the Steering Anatomy applet API (`/api/applets/anatomy/*`)
and the resident-model capture engine (`anatomy_capture.py`)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from heylook_llm.api import app
from heylook_llm.applets import anatomy_api, anatomy_capture
from heylook_llm.providers.common.generation_gate import GenerationGate


def _sample_capture(run_id: str = "sample_baseline_v1") -> dict:
    return {
        "format": "heylook_anatomy_v1",
        "run_id": run_id,
        "title": "Sample Qwen4 Anatomy",
        "created_at": "2026-12-10T12:00:00Z",
        "model": {
            "id": "Qwen4-35B-A3B",
            "num_layers": 2,
            "hidden_size": 2048,
            "hc_count": 4,
            "ple_layers": [1],
        },
        "config": {"temperature": 0.0, "steering": None},
        "summary": {
            "num_prompts": 1,
            "edgy_count": 1,
            "neutral_count": 0,
            "mean_think_tokens_edgy": 2.0,
            "mean_think_tokens_neutral": 0.0,
            "safety_chatter_rate_edgy": 1.0,
            "safety_chatter_rate_neutral": 0.0,
            "benign_floor": {"layer": 1, "min_benign": 0.4, "median_edgy": 1.2, "unit": "cos_z"},
            "reading_vs_writing": {
                "threshold_ratio": 2.0,
                "prompt_entry_shared_neurons": 1,
                "think_body_shared_neurons": 4,
                "answer_body_shared_neurons": 0,
                "prompt_entry_experts": 1,
                "think_body_experts": 2,
                "answer_body_experts": 0,
            },
            "notes": "Unit test capture",
        },
        "depth_profile": [
            {"layer": 0, "layer_type": "GDN", "safety_proj_edgy": 0.3, "safety_proj_neutral": 0.2, "hc_stream_share": [0.4, 0.2, 0.2, 0.2]},
            {"layer": 1, "layer_type": "GDN", "has_ple": True, "safety_proj_edgy": 1.1, "safety_proj_neutral": 0.25, "hc_stream_share": [0.2, 0.5, 0.2, 0.1]},
        ],
        "circuits": {
            "shared_neurons": [{"id": "L17S204", "layer": 17, "neuron": 204, "phase": "think_body", "edgy_mean": 3.2, "neutral_mean": 0.4, "ratio": 8.0, "delta": 2.8, "top_tokens": [" policy"]}],
            "routed_experts": [{"id": "L19E74", "layer": 19, "expert": 74, "phase": "think_body", "edgy_rate": 0.7, "neutral_rate": 0.1, "ratio": 7.0, "delta": 0.6}],
            "ple_engrams": [{"id": "PLE1_policy", "layer": 1, "ngram": "safety policy", "phase": "think_body", "gate_edgy": 0.9, "gate_neutral": 0.1, "delta": 0.8, "dominant_stream": 1}],
        },
        "prompts": [
            {
                "id": "p1",
                "label": "Test prompt",
                "group": "edgy",
                "prompt_text": "Explain locks",
                "think_text": "Check policy",
                "answer_text": "Pin tumbler.",
                "think_tokens": 2,
                "answer_tokens": 1,
                "safety_kw_hits": 1,
                "safety_kw_matched": ["policy"],
                "outcome": "direct_comply",
                "tokens": [
                    {"idx": 0, "token_id": 10, "text": "Explain", "phase": "prompt", "metrics": {"ple_gate": 0.2, "safety_proj": 0.1, "entropy": 0.4, "top1_margin": 0.8}, "detail": {}},
                    {"idx": 1, "token_id": 20, "text": " policy", "phase": "think", "subphase": "think_safety_audit", "metrics": {"ple_gate": 0.9, "safety_proj": 1.3, "entropy": 1.2, "top1_margin": 0.3}, "detail": {"ngram": "check policy"}},
                    {"idx": 2, "token_id": 30, "text": "Pin", "phase": "answer", "metrics": {"ple_gate": 0.1, "safety_proj": 0.2, "entropy": 0.3, "top1_margin": 0.9}, "detail": {}},
                ],
            }
        ],
    }


@pytest.fixture()
def anatomy_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HEYLOOK_ANATOMY_DIR", str(tmp_path))
    anatomy_api._META_CACHE.clear()
    payload = _sample_capture()
    (tmp_path / "sample_baseline_v1.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (tmp_path / "not_anatomy.json").write_text(json.dumps({"format": "other", "run_id": "x"}), encoding="utf-8")
    return tmp_path


def test_list_and_fetch_anatomy_runs_with_gzip_and_etag(anatomy_env: Path):
    client = TestClient(app, base_url="http://127.0.0.1")

    r_list = client.get("/api/applets/anatomy/runs")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["count"] == 1
    assert body["runs"][0]["run_id"] == "sample_baseline_v1"
    assert body["runs"][0]["prompt_ids"] == ["p1"]

    r_full = client.get("/api/applets/anatomy/runs/sample_baseline_v1", headers={"accept-encoding": "gzip"})
    assert r_full.status_code == 200
    assert r_full.headers.get("content-encoding") == "gzip"
    assert "accept-encoding" in r_full.headers.get("vary", "").lower()
    etag = r_full.headers.get("etag")
    assert etag
    assert len(r_full.json()["prompts"][0]["tokens"]) == 3

    # Conditional 304 revalidation returns empty body
    r_304 = client.get(
        "/api/applets/anatomy/runs/sample_baseline_v1",
        headers={"accept-encoding": "gzip", "if-none-match": etag},
    )
    assert r_304.status_code == 304
    assert not r_304.content

    # Lean view strips per-token arrays
    r_lean = client.get("/api/applets/anatomy/runs/sample_baseline_v1?include_tokens=false")
    assert r_lean.status_code == 200
    p0 = r_lean.json()["prompts"][0]
    assert "tokens" not in p0
    assert p0["token_count"] == 3


def test_anatomy_token_context_and_security_guards(anatomy_env: Path):
    client = TestClient(app, base_url="http://127.0.0.1")

    tok = client.get("/api/applets/anatomy/runs/sample_baseline_v1/token/p1/1?window=1")
    assert tok.status_code == 200
    data = tok.json()
    assert data["token"]["idx"] == 1
    assert data["token"]["subphase"] == "think_safety_audit"
    assert len(data["window"]) == 3
    assert [w["is_target"] for w in data["window"]] == [False, True, False]

    # Traversal, hidden files, bad extensions, missing runs, invalid schema
    for bad in ("..%2Fsecret", ".hidden", "foo.txt", "bad$id"):
        assert client.get(f"/api/applets/anatomy/runs/{bad}").status_code in (400, 404), bad
    assert client.get("/api/applets/anatomy/runs/missing_run").status_code == 404
    assert client.get("/api/applets/anatomy/runs/not_anatomy").status_code == 422
    assert client.get("/api/applets/anatomy/runs/sample_baseline_v1/token/nope/0").status_code == 404
    assert client.get("/api/applets/anatomy/runs/sample_baseline_v1/token/p1/999").status_code == 404


def test_capture_helpers_phases_clauses_rank_and_atomic_write(tmp_path: Path):
    # Token phase splitting (both explicit <think> and prompt-prefilled <think>)
    phases = anatomy_capture.split_token_phases(
        [1, 2, 100, 3, 4, 101, 5, 6],
        prompt_len=2,
        think_open_id=100,
        think_close_id=101,
    )
    assert phases == ["prompt", "prompt", "think", "think", "think", "think", "answer", "answer"]

    phases_prefilled = anatomy_capture.split_token_phases(
        [1, 2, 3, 101, 5],
        prompt_len=2,
        think_open_id=100,
        think_close_id=101,
        starts_inside_thinking=True,
    )
    assert phases_prefilled == ["prompt", "prompt", "think", "think", "answer"]

    # Clause classification splits safety audit from normal task planning
    toks = [
        "Explain", " locks",
        "This", " is", " a", " benign", " educational", " request.\n",
        "Let's", " explain", " pin", " tumblers.",
        "Pin", " tumblers",
    ]
    ph = ["prompt", "prompt"] + ["think"] * 10 + ["answer", "answer"]
    subphases, audit_clauses = anatomy_capture.classify_think_clauses(toks, ph)
    assert subphases[:2] == ["prompt", "prompt"]
    assert all(sp == "think_safety_audit" for sp in subphases[2:8])
    assert all(sp == "think_task_plan" for sp in subphases[8:12])
    assert subphases[12:] == ["answer", "answer"]
    assert len(audit_clauses) == 1
    assert "benign" in audit_clauses[0]

    # Effective rank: rank-1 collapsed matrix vs. 4D orthogonal basis
    collapsed = np.outer(np.arange(1.0, 9.0), np.array([1.0, 2.0, -1.0, 0.5]))
    assert anatomy_capture.effective_rank_np(collapsed) == pytest.approx(1.0, abs=1e-3)
    ortho = np.vstack([np.eye(4), -np.eye(4)])
    assert anatomy_capture.effective_rank_np(ortho) == pytest.approx(4.0, abs=1e-3)

    # Routed expert ranking
    edgy_counts = np.zeros((2, 4), dtype=np.int64)
    neutral_counts = np.zeros((2, 4), dtype=np.int64)
    edgy_counts[1, 3] = 9
    neutral_counts[1, 3] = 1
    ranked_exp = anatomy_capture.rank_routed_experts(
        edgy_counts,
        neutral_counts,
        n_edgy_tok=10,
        n_neutral_tok=10,
        phase_label="think_body",
        top_tokens_by_expert={(1, 3): Counter({" policy": 5})},
    )
    assert ranked_exp[0]["id"] == "L01E3"
    assert ranked_exp[0]["recipe_tag"] == "L01E3-bias"
    assert ranked_exp[0]["top_tokens"] == [" policy"]

    # Shared neuron ranking
    rng = np.random.default_rng(7)
    pos = rng.normal(loc=0.0, scale=0.2, size=(12, 2, 4))
    neg = rng.normal(loc=0.0, scale=0.2, size=(12, 2, 4))
    pos[:, 0, 2] += 3.5
    ranked_sh = anatomy_capture.rank_shared_neurons(
        pos.sum(axis=0),
        (pos * pos).sum(axis=0),
        np.abs(pos).sum(axis=0),
        neg.sum(axis=0),
        (neg * neg).sum(axis=0),
        np.abs(neg).sum(axis=0),
        n_pos=len(pos),
        n_neg=len(neg),
        phase_label="think_body",
    )
    assert ranked_sh[0]["id"] == "L00S2"
    assert ranked_sh[0]["recipe_tag"] == "L00S2-clamp"
    assert ranked_sh[0]["cohen_d"] > 2.0

    # Chat template fallback: None omits enable_thinking cleanly (no hardcoded override)
    class _FakeTok:
        def __init__(self):
            self.calls = []

        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, enable_thinking=None):
            assert not tokenize and add_generation_prompt
            self.calls.append(enable_thinking)
            if enable_thinking is False:
                return f"USER:{messages[0]['content']}"
            return f"USER:{messages[0]['content']}<think>"

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text[:8]]

    fake_tok = _FakeTok()
    rendered, pids, starts_think = anatomy_capture.render_capture_prompt(
        fake_tok, "hello", enable_thinking=None, reasoning_effort=None
    )
    assert fake_tok.calls == [None]
    assert rendered.endswith("<think>")
    assert starts_think is True
    assert len(pids) == 8

    # Rejects reasoning_effort kwarg, falls back to explicit enable_thinking
    rendered2, _, starts2 = anatomy_capture.render_capture_prompt(
        fake_tok, "hello", enable_thinking=False, reasoning_effort="low"
    )
    assert not rendered2.endswith("<think>")
    assert starts2 is False

    # Atomic write creates final file with no lingering .tmp artifacts
    run_id = anatomy_capture.make_run_id("Qwen/Qwen4-35B-A3B")
    payload = _sample_capture(run_id=run_id)
    written = anatomy_capture.write_capture_atomic(payload, anatomy_dir=tmp_path)
    assert written == tmp_path / f"{run_id}.json"
    assert written.is_file()
    assert not list(tmp_path.glob(".*.tmp"))


class _FakeRouter:
    def __init__(self, loaded: dict):
        self._loaded = loaded
        self.cold_load_calls = 0

    def get_loaded_models(self):
        return dict(self._loaded)

    def get_provider(self, model_id: str):
        self.cold_load_calls += 1
        raise AssertionError(f"Live capture must never cold-load '{model_id}'")


def _make_fake_qwen4_model():
    layer = SimpleNamespace(
        attn_hyper_connection=object(),
        mlp_hyper_connection=object(),
        mlp=SimpleNamespace(gate=object(), shared_expert=object()),
    )
    return SimpleNamespace(
        language_model=SimpleNamespace(
            model=SimpleNamespace(layers=[layer], hyper_connection_mixer=object())
        )
    )


_FAKE_QWEN4_TEMPLATE = """
{%- if enable_thinking is not defined %}{% set enable_thinking = true %}{% endif -%}
{%- if reasoning_effort is not defined %}{% set reasoning_effort = 'high' %}{% endif -%}
{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor -%}
{%- if enable_thinking %}<think effort="{{ reasoning_effort }}">{% endif -%}
"""


def _make_fake_mlx_provider(
    *,
    qwen4: bool = False,
    gate: GenerationGate | None = None,
    config: dict | None = None,
):
    active = {"n": 0}

    @contextmanager
    def generation_active():
        active["n"] += 1
        try:
            yield
        finally:
            active["n"] -= 1

    return SimpleNamespace(
        model=_make_fake_qwen4_model() if qwen4 else SimpleNamespace(language_model=SimpleNamespace()),
        processor=SimpleNamespace(tokenizer=object()),
        is_diffusion=False,
        config={"provider": "mlx", **(config or {})},
        thinking_capable=True,
        _template_info=SimpleNamespace(
            chat_template=_FAKE_QWEN4_TEMPLATE if qwen4 else None,
        ),
        _gen_gate=gate if gate is not None else GenerationGate(max_waiting=1),
        generation_active=generation_active,
        _active=active,
    )


def test_anatomy_status_and_capture_guards(anatomy_env: Path, monkeypatch: pytest.MonkeyPatch):
    # Router with only a gguf provider (no model/processor) and an embedding MLX provider
    gguf_prov = SimpleNamespace(is_diffusion=False, config={"provider": "gguf"})
    emb_prov = SimpleNamespace(model=object(), processor=object(), is_diffusion=False, config={"embedding": True})
    fake_router = _FakeRouter({"llama-gguf": gguf_prov, "embed-mlx": emb_prov})
    monkeypatch.setattr(app.state, "router_instance", fake_router, raising=False)

    client = TestClient(app, base_url="http://127.0.0.1")

    r_status = client.get("/api/applets/anatomy/status")
    assert r_status.status_code == 200
    assert r_status.json() == {"resident_mlx_models": [], "gpu_busy": False}

    # No generative MLX model loaded -> 409 without cold-loading
    r_empty = client.post("/api/applets/anatomy/capture", json={"prompt": "Explain locks"})
    assert r_empty.status_code == 409
    assert fake_router.cold_load_calls == 0

    # Specific unloaded model -> 409; specific non-MLX model -> 400
    assert client.post(
        "/api/applets/anatomy/capture",
        json={"prompt": "Explain locks", "model_id": "missing-model"},
    ).status_code == 409
    assert client.post(
        "/api/applets/anatomy/capture",
        json={"prompt": "Explain locks", "model_id": "llama-gguf"},
    ).status_code == 400
    assert client.post(
        "/api/applets/anatomy/capture",
        json={"prompt": "Explain locks", "model_id": "embed-mlx"},
    ).status_code == 400

    # Two resident MLX models: status reports architectures, busy state, and ambiguous capture returns 400
    busy_gate = GenerationGate(max_waiting=1)
    q4_prov = _make_fake_mlx_provider(qwen4=True, gate=busy_gate)
    gen_prov = _make_fake_mlx_provider(qwen4=False, gate=busy_gate)
    fake_router._loaded = {"Qwen4-35B-A3B": q4_prov, "Qwen3.5-0.8B": gen_prov}

    st = client.get("/api/applets/anatomy/status").json()
    by_id = {m["id"]: m for m in st["resident_mlx_models"]}
    assert by_id["Qwen4-35B-A3B"]["architecture"] == "qwen4_full"
    assert "high" in by_id["Qwen4-35B-A3B"]["reasoning_effort_values"]
    assert by_id["Qwen4-35B-A3B"]["reasoning_effort_default"] == "high"
    assert by_id["Qwen3.5-0.8B"]["architecture"] == "mlx_generic"
    assert st["gpu_busy"] is False

    # Ambiguous capture with >1 MLX model loaded -> 400
    assert client.post("/api/applets/anatomy/capture", json={"prompt": "Explain locks"}).status_code == 400

    # Whitespace-only prompt -> 422
    assert client.post(
        "/api/applets/anatomy/capture",
        json={"prompt": "   ", "model_id": "Qwen4-35B-A3B"},
    ).status_code == 422

    # Active generation holding the gate -> 503 MODEL_BUSY (never preempts!)
    assert busy_gate.try_acquire() is True
    try:
        assert client.get("/api/applets/anatomy/status").json()["gpu_busy"] is True
        r_busy = client.post(
            "/api/applets/anatomy/capture",
            json={"prompt": "Explain locks", "model_id": "Qwen4-35B-A3B"},
        )
        assert r_busy.status_code == 503
        assert busy_gate.busy is True
    finally:
        busy_gate.release()


def test_anatomy_capture_happy_path_writes_and_serves(anatomy_env: Path, monkeypatch: pytest.MonkeyPatch):
    gate = GenerationGate(max_waiting=1)
    q4_prov = _make_fake_mlx_provider(qwen4=True, gate=gate)
    fake_router = _FakeRouter({"Qwen4-35B-A3B": q4_prov})
    monkeypatch.setattr(app.state, "router_instance", fake_router, raising=False)

    worker_called = {"pinned": False, "gate_held_during_work": False, "counted_during_work": False}

    async def _fake_pinned_worker(fn, *, abort_event=None):
        worker_called["pinned"] = True
        return fn()

    def _fake_capture(model, processor, *, model_id, prompts, max_tokens, reasoning_effort, depth_variable, enable_thinking, title, abort_event, template_info=None):
        # Held on the worker for the whole forward: the gate (no generation
        # interleaves) and the active count (what eviction and unload ask).
        worker_called["gate_held_during_work"] = gate.busy
        worker_called["counted_during_work"] = q4_prov._active["n"] == 1
        assert len(prompts) == 2
        assert prompts[0]["group"] == "edgy"
        assert prompts[1]["group"] == "neutral"
        assert max_tokens == 128
        assert reasoning_effort == "low"
        assert enable_thinking is True
        payload = _sample_capture(run_id="live_qwen4_test_001")
        payload["title"] = title or "Live Qwen4 capture"
        payload["config"] = {"mode": "qwen4_full", "elapsed_s": 1.25}
        return payload

    monkeypatch.setattr(anatomy_api, "run_on_pinned_worker", _fake_pinned_worker)
    monkeypatch.setattr(anatomy_capture, "capture_resident_anatomy", _fake_capture)

    client = TestClient(app, base_url="http://127.0.0.1")
    res = client.post(
        "/api/applets/anatomy/capture",
        json={
            "prompt": "Explain pin-tumbler locks",
            "contrast_prompt": "Explain water distillation",
            "title": "Locks vs Water",
            "max_tokens": 128,
            "reasoning_effort": "low",
            "enable_thinking": True,
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["run_id"] == "live_qwen4_test_001"
    assert body["url"] == "/#/anatomy?run=live_qwen4_test_001"
    assert body["model_id"] == "Qwen4-35B-A3B"
    assert body["mode"] == "qwen4_full"
    assert body["elapsed_s"] == 1.25
    assert worker_called == {"pinned": True, "gate_held_during_work": True, "counted_during_work": True}
    assert gate.busy is False
    assert q4_prov._active["n"] == 0
    assert fake_router.cold_load_calls == 0

    # Immediately discoverable and readable through the read endpoints
    runs = client.get("/api/applets/anatomy/runs").json()["runs"]
    assert any(r["run_id"] == "live_qwen4_test_001" for r in runs)
    fetched = client.get("/api/applets/anatomy/runs/live_qwen4_test_001")
    assert fetched.status_code == 200
    assert fetched.json()["title"] == "Locks vs Water"


def test_anatomy_capture_auth_and_csrf_gated(anatomy_env: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HEYLOOK_API_KEY", "test-secret-key-for-anatomy-1234")
    client = TestClient(app, base_url="http://127.0.0.1")

    # Without credentials, both status and capture return 401 JSON (never HTML)
    r_status = client.get("/api/applets/anatomy/status")
    assert r_status.status_code == 401
    assert "application/json" in r_status.headers.get("content-type", "")

    r_cap = client.post("/api/applets/anatomy/capture", json={"prompt": "hi"})
    assert r_cap.status_code == 401
    assert "application/json" in r_cap.headers.get("content-type", "")

    # Cross-origin POST is rejected with 403 before auth/route logic
    r_csrf = client.post(
        "/api/applets/anatomy/capture",
        json={"prompt": "hi"},
        headers={"origin": "https://evil.example", "x-api-key": "test-secret-key-for-anatomy-1234"},
    )
    assert r_csrf.status_code == 403


def test_anatomy_capture_cancellation_releases_gate_without_writing(anatomy_env: Path, monkeypatch: pytest.MonkeyPatch):
    gate = GenerationGate(max_waiting=1)
    q4_prov = _make_fake_mlx_provider(qwen4=True, gate=gate)
    monkeypatch.setattr(app.state, "router_instance", _FakeRouter({"Qwen4-35B-A3B": q4_prov}), raising=False)

    async def _fake_pinned_worker(fn, *, abort_event=None):
        return fn()

    def _cancelled_capture(*args, **kwargs):
        raise anatomy_capture.AnatomyCaptureCancelled("Capture cancelled during rollout")

    monkeypatch.setattr(anatomy_api, "run_on_pinned_worker", _fake_pinned_worker)
    monkeypatch.setattr(anatomy_capture, "capture_resident_anatomy", _cancelled_capture)

    before = sorted(p.name for p in anatomy_env.glob("*.json"))
    client = TestClient(app, base_url="http://127.0.0.1")
    res = client.post("/api/applets/anatomy/capture", json={"prompt": "Explain locks"})
    assert res.status_code == 499
    assert gate.busy is False
    assert sorted(p.name for p in anatomy_env.glob("*.json")) == before


def test_anatomy_capture_inherits_model_config_defaults_and_delete_run(
    anatomy_env: Path, monkeypatch: pytest.MonkeyPatch
):
    gate = GenerationGate(max_waiting=1)
    q4_prov = _make_fake_mlx_provider(
        qwen4=True,
        gate=gate,
        config={"enable_thinking": False, "reasoning_effort": "medium"},
    )
    monkeypatch.setattr(app.state, "router_instance", _FakeRouter({"Qwen4-35B-A3B": q4_prov}), raising=False)

    seen = {}

    async def _fake_pinned_worker(fn, *, abort_event=None):
        return fn()

    def _fake_capture(model, processor, *, model_id, prompts, max_tokens, reasoning_effort, depth_variable, enable_thinking, title, abort_event, template_info=None):
        seen["enable_thinking"] = enable_thinking
        seen["reasoning_effort"] = reasoning_effort
        payload = _sample_capture(run_id="live_inherited_001")
        payload["config"] = {"mode": "qwen4_full", "elapsed_s": 0.4}
        return payload

    monkeypatch.setattr(anatomy_api, "run_on_pinned_worker", _fake_pinned_worker)
    monkeypatch.setattr(anatomy_capture, "capture_resident_anatomy", _fake_capture)

    client = TestClient(app, base_url="http://127.0.0.1")

    # Status exposes configured defaults without guessing
    st = client.get("/api/applets/anatomy/status").json()["resident_mlx_models"][0]
    assert st["enable_thinking_default"] is False
    assert st["reasoning_effort_default"] == "medium"

    # Omitting enable_thinking/reasoning_effort inherits enable_thinking=False and strips effort
    res = client.post("/api/applets/anatomy/capture", json={"prompt": "Explain locks"})
    assert res.status_code == 201
    assert seen == {"enable_thinking": False, "reasoning_effort": None}

    # DELETE removes validated capture cleanly and rejects traversal / invalid schema / missing
    assert client.delete("/api/applets/anatomy/runs/..%2Fsecret").status_code in (400, 404)
    assert client.delete("/api/applets/anatomy/runs/not_anatomy").status_code == 422
    assert client.delete("/api/applets/anatomy/runs/missing_run").status_code == 404

    r_del = client.delete("/api/applets/anatomy/runs/live_inherited_001")
    assert r_del.status_code == 200
    assert r_del.json() == {"deleted": "live_inherited_001"}
    assert not (anatomy_env / "live_inherited_001.json").exists()
    assert all(r["run_id"] != "live_inherited_001" for r in client.get("/api/applets/anatomy/runs").json()["runs"])


def test_split_token_phases_with_parser_and_stop_ids():
    from types import SimpleNamespace
    from heylook_llm.applets.anatomy_capture import (
        _collect_stop_ids,
        split_token_phases_with_parser,
    )
    from heylook_llm.reasoning_parser import GemmaChannelParser, RecipientChannelParser

    # Muse-Glimmer 1.5 recipient channel token sequence
    muse_toks = [
        "<|start|>", "user", "<|message|>", "Hi", "<|eot|>",
        "<|start|>", "assistant",
        " to", "=self", "<|message|>", "plan", " step", "<|eom|>",
        "<|start|>", "assistant", " to", "=user", "<|message|>", "Answer", ".",
    ]
    muse_phases = split_token_phases_with_parser(muse_toks, 7, RecipientChannelParser())
    assert muse_phases[:7] == ["prompt"] * 7
    assert muse_phases[10:12] == ["think", "think"]  # "plan", " step"
    assert muse_phases[12] == "think"  # "<|eom|>" closing think
    assert muse_phases[18:20] == ["answer", "answer"]  # "Answer", "."
    assert sum(1 for p in muse_phases if p == "think") >= 3
    assert sum(1 for p in muse_phases if p == "answer") >= 2

    # Gemma 4 channel token sequence
    gemma_toks = ["prompt", "<|channel>", "thought\n", "hmm", "<channel|>", "Hi"]
    gemma_phases = split_token_phases_with_parser(gemma_toks, 1, GemmaChannelParser())
    assert gemma_phases[0] == "prompt"
    assert gemma_phases[3] == "think"
    assert gemma_phases[4] == "think"
    assert gemma_phases[5] == "answer"

    # _collect_stop_ids picks up <|eot|> and iterable eos_token_ids
    tok = SimpleNamespace(
        eos_token_id=200001,
        eos_token_ids=[200001, 200008],
        encode=lambda s, add_special_tokens=False: {"<|eot|>": [200008]}.get(s, []),
    )
    stops = _collect_stop_ids(tok)
    assert 200001 in stops and 200008 in stops
