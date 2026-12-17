# tests/contract/test_model_fit.py
"""POST /v1/admin/models/{id}/fit -- the memory-fit endpoint.

The COMPUTATION is pinned by tests/unit/test_ram_fit.py; these tests pin the
route contract: 404/422 shapes, override semantics (candidate config edits,
null = reset), the provider-derived hard_working_set flag, and that the
response is the structured report the v3 fit meter renders verbatim.

Ceiling reads are monkeypatched -- contract tests run under mocked MLX and
on arbitrary machines, so live vm_stat/device_info numbers would make every
assertion machine-shaped.
"""

import pytest

from heylook_llm import ram_fit


@pytest.fixture
def stable_ceilings(monkeypatch, tmp_path):
    """Deterministic ceilings + a real weights dir wired into the test model."""
    monkeypatch.setattr(ram_fit, "usable_gb", lambda: 100.0)
    monkeypatch.setattr(ram_fit, "metal_ceilings", lambda: {
        "device": "TestGPU", "working_set_gb": 80.0,
        "max_buffer_gb": 60.0, "sysctl_wired_mb": 0,
    })
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"\0" * (1 * ram_fit.GB))
    return weights


class TestFitEndpoint:
    def test_unknown_model_404s(self, client):
        res = client.post("/v1/admin/models/no-such-model/fit", json={})
        assert res.status_code == 404

    def test_missing_model_path_422s_with_field(self, client):
        # The mock service's test model points at /fake/mlx-model.
        res = client.post("/v1/admin/models/test-mlx-model/fit", json={})
        assert res.status_code == 422
        assert res.json()["detail"]["field"] == "model_path"

    def test_existing_dir_with_no_weight_files_422s(self, client, tmp_path, mock_service, monkeypatch):
        """The half the "does not exist" guard could not see (v1.79.56).

        The route used to require BOTH `weights_gb == 0.0` AND the exact note
        `"model_path does not exist"`, which `size_config_gb` emits only from
        its path-missing branch. A directory that EXISTS and holds no
        `*.safetensors`/`*.gguf` -- an interrupted download, a path one level
        too high, a checkpoint in another format -- sizes to `(0.0, [])`, so
        the guard did not fire and the endpoint answered `verdict: "pass"`
        for a model it could not size. Zero GiB clears every ceiling, so that
        is the gate waving through the exact case it exists to refuse.
        """
        empty = tmp_path / "interrupted-download"
        empty.mkdir()
        (empty / "config.json").write_text("{}")  # looks like a model dir
        monkeypatch.setattr(
            mock_service.get_config("test-mlx-model").config, "model_path", str(empty)
        )
        res = client.post("/v1/admin/models/test-mlx-model/fit", json={})
        assert res.status_code == 422, (
            f"an unsizeable model answered {res.status_code}: {res.json()}"
        )
        assert res.json()["detail"]["field"] == "model_path"
        # The REASON is carried, not a fixed sentence -- "no weight files
        # found" and "model_path does not exist" are different diagnoses and
        # the caller cannot tell them apart from a bare 422.
        assert res.json()["detail"]["error"] == "no weight files found"

    def test_fit_report_shape_and_mlx_hard_flag(self, client, stable_ceilings, mock_service, monkeypatch):
        monkeypatch.setattr(
            mock_service.get_config("test-mlx-model").config, "model_path", str(stable_ceilings)
        )
        res = client.post(
            "/v1/admin/models/test-mlx-model/fit",
            json={"headroom_gb": 4.0},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["hard_working_set"] is True  # provider mlx, not layout
        assert body["verdict"] == "pass"
        assert body["weights_gb"] == pytest.approx(1.0)
        assert body["headroom_gb"] == 4.0
        assert body["reclaimable_gb"] == 100.0
        assert body["working_set_gb"] == 80.0
        assert body["kv_headroom_gb"] == pytest.approx(79.0)
        assert body["sysctl_suggest_mb"] is None  # under the ceiling: no hint
        ceilings = [line["ceiling"] for line in body["lines"]]
        assert ceilings == ["reclaimable_ram", "metal_working_set"]
        assert all(line["verdict"] == "pass" for line in body["lines"])

    def test_overrides_are_candidate_state(self, client, stable_ceilings, mock_service, monkeypatch):
        # A configured optional sidecar is counted in baseline; nulling it via
        # config_overrides drops it (reset-to-default, the PATCH spelling),
        # while supplying new *_path strings over HTTP is stripped for security.
        sidecar = stable_ceilings.parent / "draft.safetensors"
        sidecar.write_bytes(b"\0" * ram_fit.GB)
        cfg = mock_service.get_config("test-mlx-model").config
        monkeypatch.setattr(cfg, "model_path", str(stable_ceilings))
        monkeypatch.setattr(cfg, "draft_model_path", str(sidecar))
        with_sidecar = client.post(
            "/v1/admin/models/test-mlx-model/fit",
            json={},
        )
        assert with_sidecar.status_code == 200
        assert with_sidecar.json()["weights_gb"] == pytest.approx(2.0)
        nulled = client.post(
            "/v1/admin/models/test-mlx-model/fit",
            json={"config_overrides": {"draft_model_path": None}},
        )
        assert nulled.status_code == 200
        assert nulled.json()["weights_gb"] == pytest.approx(1.0)
        # Attacker-supplied *_path string overrides are ignored
        ignored = client.post(
            "/v1/admin/models/test-mlx-model/fit",
            json={"config_overrides": {"model_path": "/etc", "mmproj_path": str(sidecar)}},
        )
        assert ignored.status_code == 200
        assert ignored.json()["weights_gb"] == pytest.approx(2.0)

    def test_fit_is_read_only(self, client, stable_ceilings, mock_service):
        before = mock_service.get_config("test-mlx-model").config.model_dump()
        client.post(
            "/v1/admin/models/test-mlx-model/fit",
            json={"config_overrides": {"model_path": str(stable_ceilings)}},
        )
        after = mock_service.get_config("test-mlx-model").config.model_dump()
        assert before == after, "a fit evaluation must never write config"
