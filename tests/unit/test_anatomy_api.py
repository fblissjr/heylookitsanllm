"""Unit tests for the read-only Steering Anatomy applet API (`/api/applets/anatomy/*`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from heylook_llm.api import app
from heylook_llm.applets import anatomy_api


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
