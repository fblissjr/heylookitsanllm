"""The monitoring routes answer after the v1.79.67 split of api.py.

They moved from the app module into monitoring_api.py, and the metrics
route kept calling the collector getter by its old private name: the
schema still listed the path, the unit and contract suites stayed green,
and the perf page's RAM value never populated. A route that exists in the
schema is not a route that works; these hit each one.
"""


class TestMonitoringRoutesAnswer:
    def test_system_metrics_answers_with_system_and_models(self, client):
        res = client.get("/v1/system/metrics")
        assert res.status_code == 200, res.text
        body = res.json()
        assert "system" in body and "models" in body

    def test_capabilities_answers_with_the_server_version(self, client):
        res = client.get("/v1/capabilities")
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["server_version"] and "messages" in body["endpoints"]
        assert "standard_vision" not in body["endpoints"]  # the OpenAI wire's entry is gone
        if body["metal"].get("available"):
            # It read a key MLX does not have and answered "Unknown" on every Mac.
            import mlx.core as mx
            assert body["metal"]["device_name"] == mx.device_info()["device_name"]

    def test_performance_profile_answers(self, client):
        assert client.get("/v1/performance/profile/1h").status_code == 200
        assert client.get("/v1/performance/profile/2h").status_code == 400

    def test_cache_clear_answers_busy_not_an_empty_success(self, client):
        """A model that could not be cleared used to come back 200
        {"deleted_count": 0} with its cache intact."""
        from heylook_llm.providers.common.generation_gate import ModelBusyError

        class _Busy:
            def clear_cache(self):
                raise ModelBusyError("MODEL_BUSY: cannot clear the prompt cache of 'busy-m' "
                                     "while it is generating.")

        class _Idle:
            def clear_cache(self):
                return True

        client.app.state.router_instance.providers.update({"busy-m": _Busy(), "idle-m": _Idle()})
        one = client.post("/v1/cache/clear", json={"model": "busy-m"})
        one_err = one.json()["error"]
        assert one.status_code == 503
        assert one_err["code"] == "model_overloaded"
        assert one.headers.get("Retry-After") == "1"
        assert "busy-m" in one_err["message"] and "MODEL_BUSY" not in one_err["message"]
        every = client.post("/v1/cache/clear", json={})
        every_err = every.json()["error"]
        assert every.status_code == 503
        assert every_err["code"] == "model_overloaded"
        assert every.headers.get("Retry-After") == "1"
        assert "1 other cache(s) were cleared" in every_err["message"]
        assert "MODEL_BUSY" not in every_err["message"]
        idle = client.post("/v1/cache/clear", json={"model": "idle-m"})
        assert idle.status_code == 200 and idle.json() == {"deleted_count": 1}

    def test_cache_clear_unloads_a_model_that_cannot_clear_while_running(self, client, monkeypatch):
        """llama-server refuses to empty its caches, so a clear used to be a
        200 with nothing cleared."""
        router = client.app.state.router_instance
        seen = []

        def unload(model_id):
            if model_id == "busy-gguf":
                raise RuntimeError("Model 'busy-gguf' is generating.")
            seen.append(model_id)
            return True

        class _Gguf:
            CACHE_CLEARED_BY_UNLOAD = True

            def clear_cache(self):
                raise AssertionError("asked a gguf model to clear in place")

        monkeypatch.setattr(router, "unload_model", unload, raising=False)
        router.providers.update({"g": _Gguf(), "busy-gguf": _Gguf()})
        ok = client.post("/v1/cache/clear", json={"model": "g"})
        assert (ok.status_code, ok.json(), seen) == (200, {"deleted_count": 1}, ["g"])
        assert client.post("/v1/cache/clear", json={"model": "busy-gguf"}).status_code == 503

    def test_each_route_carries_its_tag_once(self, client):
        paths = client.get("/openapi.json").json()["paths"]
        for path in ("/v1/system/metrics", "/v1/capabilities", "/v1/cache/clear", "/v1/models"):
            for op in paths[path].values():
                tags = op.get("tags", [])
                assert len(tags) == len(set(tags)) == 1, f"{path}: {tags}"
