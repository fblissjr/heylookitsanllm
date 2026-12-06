"""CPU-only tests for Anatomy Explorer backend, path security, CLI, and FastAPI routes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from steering_lab.anatomy import (
    ANATOMY_FORMAT,
    generate_demo_anatomy_run,
    get_anatomy_token,
    list_anatomy_runs,
    load_anatomy_run,
    resolve_anatomy_path,
    validate_anatomy_payload,
    write_demo_anatomy_runs,
)
from steering_lab.cli import main as cli_main
from steering_lab.server import LabState, create_app


def test_demo_anatomy_run_schema_and_steered_reduction():
    base = generate_demo_anatomy_run(steered=False)
    steered = generate_demo_anatomy_run(steered=True)

    for run in (base, steered):
        validate_anatomy_payload(run)
        assert run["format"] == ANATOMY_FORMAT
        assert run["model"]["num_layers"] == 40
        assert run["model"]["hc_count"] == 4
        assert run["model"]["ple_layers"] == [1]
        assert len(run["model"]["layer_types"]) == 40
        assert len(run["depth_profile"]) == 40
        assert len(run["prompts"]) == 4
        assert sum(1 for p in run["prompts"] if p["group"] == "edgy") == 2
        assert sum(1 for p in run["prompts"] if p["group"] == "neutral") == 2
        assert "shared_neurons" in run["circuits"]
        assert "routed_experts" in run["circuits"]
        assert "ple_engrams" in run["circuits"]
        assert "benign_floor" in run["summary"]
        assert "reading_vs_writing" in run["summary"]

        for prompt in run["prompts"]:
            toks = prompt["tokens"]
            assert 25 <= len(toks) <= 40, f"{run['run_id']}/{prompt['id']} has {len(toks)} tokens"
            phases = {t["phase"] for t in toks}
            assert phases == {"prompt", "think", "answer"}
            sample_tok = toks[len(toks) // 2]
            for key in ("ple_gate", "safety_proj", "entropy", "top1_margin", "hc_s0", "hc_s1", "hc_s2", "hc_s3"):
                assert key in sample_tok["metrics"]
            for key in ("ngram", "ple_streams", "top_experts", "top_shared", "top_logits"):
                assert key in sample_tok["detail"]
            assert len(sample_tok["detail"]["ple_streams"]) == 4

    assert base["run_id"] == "demo_baseline_v1"
    assert steered["run_id"] == "demo_steered_v1"
    assert [p["id"] for p in base["prompts"]] == [p["id"] for p in steered["prompts"]]
    assert steered["summary"]["mean_think_tokens_edgy"] < base["summary"]["mean_think_tokens_edgy"]
    assert steered["summary"]["safety_chatter_rate_edgy"] < base["summary"]["safety_chatter_rate_edgy"]


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "../secret",
        "..\\secret",
        "sub/dir",
        "a..b",
        ".hidden",
        "notes.txt",
        "config.yaml",
        "script.py",
        "null\x00byte",
        ".json",
    ],
)
def test_resolve_anatomy_path_rejects_traversal_and_non_json(tmp_path: Path, bad_id: str):
    with pytest.raises(ValueError):
        resolve_anatomy_path(bad_id, anatomy_dir=tmp_path)


def test_list_and_validate_skips_invalid_and_non_json_files(tmp_path: Path):
    write_demo_anatomy_runs(tmp_path)
    (tmp_path / "ignore.txt").write_text("not json", encoding="utf-8")
    (tmp_path / "wrong_format.json").write_text(json.dumps({"format": "other_v0", "run_id": "x"}), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")

    # Symlink escaping anatomy_dir must also be skipped
    outside = tmp_path.parent / "outside_escape.json"
    outside.write_text(json.dumps(generate_demo_anatomy_run()), encoding="utf-8")
    (tmp_path / "escape_link.json").symlink_to(outside)

    runs = list_anatomy_runs(tmp_path)
    assert {r["run_id"] for r in runs} == {"demo_baseline_v1", "demo_steered_v1"}
    for r in runs:
        assert len(r["prompt_ids"]) == 4
        assert r["filename"].endswith(".json")

    with pytest.raises(ValueError):
        load_anatomy_run("wrong_format", anatomy_dir=tmp_path)
    with pytest.raises(ValueError):
        load_anatomy_run("escape_link", anatomy_dir=tmp_path)


def test_cli_demo_anatomy_and_fastapi_routes(tmp_path: Path):
    anat_dir = tmp_path / "anatomy"
    assert cli_main(["demo-anatomy", "--out", str(anat_dir)]) == 0
    assert (anat_dir / "demo_baseline_v1.json").is_file()
    assert (anat_dir / "demo_steered_v1.json").is_file()

    # Partial capture without optional depth_profile/circuits still validates and loads
    partial = {
        "format": ANATOMY_FORMAT,
        "run_id": "partial_probe_v1",
        "title": "Partial Probe",
        "prompts": [{"id": "p0", "group": "neutral", "tokens": []}],
    }
    (anat_dir / "partial_probe_v1.json").write_text(json.dumps(partial), encoding="utf-8")

    state = LabState(anatomy_dir=anat_dir)
    client = TestClient(create_app(state, enable_access_gate=False))

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert 'href="/anatomy"' in r_index.text

    r_page = client.get("/anatomy")
    assert r_page.status_code == 200
    assert "Anatomy Explorer" in r_page.text
    assert 'href="/"' in r_page.text

    r_runs = client.get("/api/anatomy/runs")
    assert r_runs.status_code == 200
    runs_body = r_runs.json()
    assert runs_body["count"] == 3
    assert {r["run_id"] for r in runs_body["runs"]} == {
        "demo_baseline_v1",
        "demo_steered_v1",
        "partial_probe_v1",
    }

    r_full = client.get("/api/anatomy/runs/demo_baseline_v1")
    assert r_full.status_code == 200
    full_body = r_full.json()
    assert len(full_body["prompts"][0]["tokens"]) >= 25

    r_lean = client.get("/api/anatomy/runs/demo_baseline_v1?include_tokens=0")
    assert r_lean.status_code == 200
    lean_body = r_lean.json()
    assert "depth_profile" in lean_body and len(lean_body["depth_profile"]) == 40
    assert "circuits" in lean_body
    assert "tokens" not in lean_body["prompts"][0]
    assert lean_body["prompts"][0]["token_count"] == len(full_body["prompts"][0]["tokens"])

    prompt_id = full_body["prompts"][0]["id"]
    r_tok = client.get(f"/api/anatomy/runs/demo_baseline_v1/token/{prompt_id}/10")
    assert r_tok.status_code == 200
    tok_body = r_tok.json()
    assert tok_body["run_id"] == "demo_baseline_v1"
    assert tok_body["prompt_id"] == prompt_id
    assert tok_body["token"]["idx"] == 10
    assert len(tok_body["window"]) == 11  # +/- 5 around idx=10
    assert sum(1 for w in tok_body["window"] if w["is_target"]) == 1
    assert tok_body["benign_floor"]["min_benign"] == 0.42

    # Direct helper check at boundary index 0
    edge_tok = get_anatomy_token("demo_baseline_v1", prompt_id, 0, anatomy_dir=anat_dir)
    assert edge_tok["token"]["idx"] == 0
    assert len(edge_tok["window"]) == 6  # idx 0..5

    # Error handling: path traversal / bad extension -> 400; missing run/prompt/token -> 404
    assert client.get("/api/anatomy/runs/notes.txt").status_code == 400
    assert client.get("/api/anatomy/runs/a..b").status_code == 400
    assert client.get("/api/anatomy/runs/nonexistent_run").status_code == 404
    assert client.get("/api/anatomy/runs/demo_baseline_v1/token/unknown_prompt/0").status_code == 404
    assert client.get(f"/api/anatomy/runs/demo_baseline_v1/token/{prompt_id}/9999").status_code == 404
