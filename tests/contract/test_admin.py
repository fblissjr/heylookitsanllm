# tests/contract/test_admin.py
#
# Contract tests for /v1/admin/models/ endpoints.

import pytest

from .conftest import TEST_MODEL_IDS


class TestAdminListModels:
    """Tests for GET /v1/admin/models (list all configs)."""

    def test_returns_model_list_with_full_config(self, client):
        """GET /v1/admin/models returns all model configs, each entry with its
        id, provider and config dict."""
        resp = client.get("/v1/admin/models")
        assert resp.status_code == 200

        data = resp.json()
        assert "models" in data
        assert "total" in data
        # Derived from the conftest roster, not counted by hand: the roster
        # carries one row per provider so provider-branching routes have every
        # arm under test, and it grows when a provider gains one.
        assert data["total"] == len(TEST_MODEL_IDS)
        for model in data["models"]:
            assert "id" in model
            assert "provider" in model
            assert "config" in model
            assert isinstance(model["config"], dict)


class TestAdminEngineRow:
    """`engine` on the admin row, answered for unloaded models: the live
    harnesses pick their arms from this endpoint without loading anything."""

    def test_answered_for_an_unloaded_model(self, client):
        """The whole point: it is derived from the config, not read off a
        loaded provider.

        A resident provider's own answer exists only on a resident process, so a
        field sourced from there would be null for every model the harness has
        not already loaded -- which is exactly the set it needs to choose from.
        Nothing in this fixture is loaded, and the answer is still there.
        """
        resp = client.get("/v1/admin/models")
        assert resp.status_code == 200
        rows = {m["id"]: m for m in resp.json()["models"]}
        row = rows["test-mlx-model"]
        assert row["loaded"] is False
        # Every MLX model runs on mlx-vlm's engine (plan W10, A2), answered
        # with no read of a model dir that does not exist.
        assert row["engine"]["runtime"]["value"] == "mlx-vlm"

    def test_single_model_route_agrees_with_the_list(self, client):
        """Both admin reads build the same response object; pin that they
        keep answering the same way rather than growing a second derivation."""
        listed = client.get("/v1/admin/models").json()["models"][0]
        single = client.get(f"/v1/admin/models/{listed['id']}").json()
        assert single["engine"] == listed["engine"]

    def test_context_length_override_is_what_the_row_reports(self, client, mock_service):
        """An MLX entry's own `config.context_length` wins over the checkpoint's
        config.json on the row, so the ceiling a client is shown is the one
        the provider enforces after the next load (the field is read at load).
        Driven through the models-page edit path (PATCH), whose response is
        the row rebuilt from the written config."""
        resp = client.patch("/v1/admin/models/test-mlx-model",
                            json={"config": {"context_length": 65536}})
        try:
            assert resp.status_code == 200, resp.text
            row = resp.json()["model"]
            assert row["engine"]["context"]["length"]["value"] == 65536
            assert row["config"]["context_length"] == 65536  # stored, so the editor shows it
            assert "context_length" in resp.json()["reload_required_fields"]
        finally:
            # Leave the roster as this test found it: later files read it.
            mock_service.update_config("test-mlx-model", {"config": {"context_length": None}})

    def test_file_only_fields_are_refused_over_http_and_nothing_is_written(self, client):
        """A program path, raw argv or a template path over HTTP would let any
        caller of the admin API run a command or read a file; they are set in
        the model's own file only. Each is refused, alongside an allowed key,
        before any writer runs."""
        from heylook_llm.config import FILE_ONLY_FIELDS

        assert FILE_ONLY_FIELDS >= {"server_binary", "extra_args", "chat_template_path"}
        before = client.get("/v1/admin/models/test-mlx-model").json()["config"]
        for field in sorted(FILE_ONLY_FIELDS):
            resp = client.patch("/v1/admin/models/test-mlx-model",
                                json={"config": {field: "x", "max_tokens": 64}})
            assert resp.status_code == 422, (field, resp.text)
            assert field in resp.text
        assert client.get("/v1/admin/models/test-mlx-model").json()["config"] == before

    def test_post_create_also_refuses_file_only_fields_over_http(self, client):
        from heylook_llm.config import FILE_ONLY_FIELDS

        for field in sorted(FILE_ONLY_FIELDS):
            resp = client.post(
                "/v1/admin/models",
                json={
                    "id": "evil-model",
                    "provider": "gguf",
                    "config": {"model_path": "/tmp/fake.gguf", field: "x"},
                },
            )
            assert resp.status_code == 422, (field, resp.text)
            assert field in resp.text

    def test_delete_missing_or_readonly_does_not_unload_resident_model(
        self, client, mock_router, monkeypatch
    ):
        unloaded: list[str] = []
        monkeypatch.setattr(mock_router, "unload_model", lambda mid, force=False: unloaded.append(mid) or True)

        resp = client.delete("/v1/admin/models/not-in-toml")
        assert resp.status_code == 404
        assert unloaded == []

        monkeypatch.setenv("HEYLOOK_READONLY_MODEL_CONFIG", "1")
        resp_ro = client.delete("/v1/admin/models/test-mlx-model")
        assert resp_ro.status_code == 409
        assert unloaded == []


class TestAdminModelStatus:
    """Tests for GET /v1/admin/models/{model_id}/status."""

    def test_status_not_shadowed_by_catchall(self, client):
        """The /status sub-resource route is not swallowed by the catch-all GET.

        This validates the route registration order fix: sub-resource routes
        (/{model_id:path}/status) must register before the greedy catch-all
        (/{model_id:path}).
        """
        # If shadowed, this would return 404 from the catch-all trying to
        # look up model_id="test-mlx-model/status"
        resp = client.get("/v1/admin/models/test-mlx-model/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "loaded" in data
        assert isinstance(data["loaded"], bool)


class TestAdminReload:
    """POST /v1/admin/models/{id}/reload[?warm=true] -- ONE server-owned
    unload+load(+warm). The browser-driven unload-then-load pair could
    strand a model unloaded if the client died between the calls; this
    route shares load's exact body, so the warm contract cannot fork."""

    def test_reload_returns_load_shape(self, client):
        resp = client.post("/v1/admin/models/test-mlx-model/reload?warm=true")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "loaded"
        assert data["model_id"] == "test-mlx-model"
        assert data["warmed"] is True
        assert isinstance(data["warm_ms"], int)

    def test_reload_of_unloaded_model_is_just_a_load(self, client, mock_router):
        mock_router.unload_model("test-mlx-model")
        resp = client.post("/v1/admin/models/test-mlx-model/reload")
        assert resp.status_code == 200
        assert resp.json()["status"] == "loaded"
        assert "warmed" not in resp.json()

    def test_reload_unknown_model_400(self, client):
        resp = client.post("/v1/admin/models/nope/reload?warm=true")
        assert resp.status_code == 400

    # A model that is generating is a CONFLICT the caller can act on --
    # previously the router's RuntimeError escaped as an opaque 500. /unload
    # shared the raw-500 mechanism, so it is a row too.
    @pytest.mark.parametrize("action", [
        pytest.param("reload", id="reload_of_a_generating_model_409s_with_the_reason"),
        pytest.param("unload", id="unload_of_a_generating_model_409s_too"),
    ])
    def test_a_generating_model_409s_with_the_reason(self, client, mock_router, monkeypatch, action):
        def _generating(model_id, force=False):
            raise RuntimeError(f"Model '{model_id}' is generating. "
                               f"Stop the generation, or use force=True to override.")
        monkeypatch.setattr(mock_router, "unload_model", _generating)
        resp = client.post(f"/v1/admin/models/test-mlx-model/{action}")
        assert resp.status_code == 409
        assert "generating" in resp.json()["detail"]

    def test_reload_refuses_while_a_load_is_in_flight(self, client, mock_router, monkeypatch):
        # unload_model cannot see an in-flight load (the provider isn't
        # published yet), so without this refusal the route would silently
        # JOIN the old-config load and report a reload that never happened.
        monkeypatch.setattr(mock_router, "is_loading",
                            lambda mid: mid == "test-mlx-model")
        resp = client.post("/v1/admin/models/test-mlx-model/reload")
        assert resp.status_code == 409
        assert "in flight" in resp.json()["detail"]
