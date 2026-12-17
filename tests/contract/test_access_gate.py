# tests/contract/test_access_gate.py
"""Contract tests for the single app-wide access gate (AccessGateMiddleware).

Covers:
  1. Exhaustive enumeration of ``app.routes`` (recursing through FastAPI's
     ``_IncludedRouter`` wrappers) asserting every non-exempt ``(path, method)``
     returns 401 without credentials so a forgotten router fails CI.
  2. All three credential types (``x-api-key``, ``Authorization: Bearer``, and
     the ``heylook_session`` cookie from ``POST /login``), including SSE
     streaming on ``POST /v1/messages`` and ``POST /logout`` revocation.
  3. Cross-origin cookie request refusal (403) across sibling subdomains,
     cross-port loopback, ``Origin: null``, scheme downgrade, and missing
     ``Origin`` + ``Sec-Fetch-Site``.
  4. Zero source-IP exemptions (loopback IPv4/IPv6 and LAN proxy peers all 401).
  5. Composition with ``HEYLOOK_ADMIN_TOKEN`` as an optional second factor on
     admin routes, and ``/v1/admin/config`` exposing gate state without ever
     echoing the key.
"""

from __future__ import annotations

import re

from fastapi.routing import APIRoute
import pytest
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from heylook_llm.auth import EXEMPT_ROUTES, SESSION_COOKIE_NAME, get_session_store

TEST_KEY = "test-gate-secret-key-9f8e7d6c5b4a"
ROTATED_KEY = "rotated-gate-secret-key-1a2b3c4d"

_PARAM_RE = re.compile(r"\{([^}:]+)(?::[^}]+)?\}")


def _walk_http_routes(routes, prefix: str = ""):
    """Yield ``(route_template, method)`` across ``app.routes`` and nested routers."""
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            yield from _walk_http_routes(inner.routes, prefix=prefix)
        elif isinstance(route, (APIRoute, Route)):
            full_path = prefix + route.path
            for method in sorted(route.methods or ()):
                if method == "OPTIONS":
                    continue
                yield (full_path, method.upper())
        elif isinstance(route, Mount) and getattr(route, "routes", None):
            yield from _walk_http_routes(route.routes, prefix=prefix + route.path.rstrip("/"))


def _concrete_path(template: str) -> str:
    """Instantiate path parameters to non-exempt sample paths."""
    if template == "/js/{rest:path}":
        return "/js/app.js"
    if template == "/css/{rest:path}":
        return "/css/protected.css"
    if template == "/v1/performance/profile/{time_range}":
        return "/v1/performance/profile/1h"
    return _PARAM_RE.sub("sample-id", template)


class TestRoutePopulationGate:
    """Every served route must sit behind the single ASGI access gate."""

    def test_exempt_routes_match_strict_allowlist_and_health_reveals_nothing(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)

        expected_exempt = frozenset({
            ("/health", "GET"),
            ("/health", "HEAD"),
            ("/login", "GET"),
            ("/login", "HEAD"),
            ("/login", "POST"),
            ("/css/tokens.css", "GET"),
            ("/css/tokens.css", "HEAD"),
            ("/css/primitives.css", "GET"),
            ("/css/primitives.css", "HEAD"),
            ("/css/app.css", "GET"),
            ("/css/app.css", "HEAD"),
            ("/js/login.js", "GET"),
            ("/js/login.js", "HEAD"),
            ("/icon.svg", "GET"),
            ("/icon.svg", "HEAD"),
            ("/favicon.ico", "GET"),
            ("/favicon.ico", "HEAD"),
        })
        assert EXEMPT_ROUTES == expected_exempt

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert client.head("/health").status_code == 200

        login_get = client.get("/login")
        assert login_get.status_code == 200
        assert 'autocomplete="current-password"' in login_get.text
        assert TEST_KEY not in login_get.text

        for asset in ("/css/tokens.css", "/css/primitives.css", "/css/app.css", "/js/login.js", "/icon.svg", "/favicon.ico"):
            assert client.get(asset).status_code == 200, asset

    def test_every_non_exempt_route_answers_401_without_credentials(
        self, app, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)

        discovered = list(_walk_http_routes(app.routes))
        discovered_templates = {tpl for tpl, _ in discovered}
        # Guard the walk itself so _IncludedRouter blind spots can never return.
        must_see = {
            "/",
            "/index.html",
            "/manifest.json",
            "/js/{rest:path}",
            "/css/{rest:path}",
            "/openapi.json",
            "/docs",
            "/redoc",
            "/login",
            "/logout",
            "/health",
            "/v1/models",
            "/v1/messages",
            "/v1/embeddings",
            "/v1/audio/transcriptions",
            "/v1/audio/speech",
            "/v1/conversations",
            "/v1/conversations/{conv_id}/generate",
            "/v1/presets",
            "/v1/admin/models",
            "/v1/admin/config",
            "/v1/system/metrics",
            "/v1/capabilities",
            "/v1/telemetry/events",
            "/v1/data/clear",
        }
        assert must_see <= discovered_templates, (
            f"Route walk missed expected mounts: {sorted(must_see - discovered_templates)}"
        )

        checked = 0
        failures: list[str] = []
        for template, method in discovered:
            path = _concrete_path(template)
            if (path, method) in EXEMPT_ROUTES:
                continue
            checked += 1
            res = client.request(method, path)
            if res.status_code != 401:
                failures.append(f"{method} {path} (from {template}) -> {res.status_code}")

        assert checked >= 50, f"Expected >=50 gated (route, method) pairs, checked {checked}"
        assert not failures, "Routes escaped the access gate:\n  " + "\n  ".join(failures)

    def test_browser_html_navigation_returns_401_with_login_page(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        res = client.get("/", headers={"Accept": "text/html,application/xhtml+xml"})
        assert res.status_code == 401
        assert "text/html" in res.headers["content-type"]
        assert 'id="login-form"' in res.text

        api_res = client.get("/v1/models", headers={"Accept": "text/html"})
        assert api_res.status_code == 401
        assert api_res.headers["content-type"] == "application/json"
        assert api_res.json()["error"]["code"] == "auth_required"


class TestNoSourceIpExemptions:
    """Loopback and LAN proxies hide real client addresses; none may be exempt."""

    @pytest.mark.parametrize(
        "peer_ip, extra_headers",
        [
            ("127.0.0.1", {}),
            ("::1", {}),
            ("192.0.2.251", {"X-Forwarded-For": "198.51.100.42", "X-Forwarded-Proto": "https"}),
        ],
    )
    def test_unauthenticated_peers_always_get_401(
        self,
        app,
        monkeypatch: pytest.MonkeyPatch,
        peer_ip: str,
        extra_headers: dict[str, str],
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        with TestClient(app, client=(peer_ip, 51234), raise_server_exceptions=False) as c:
            res = c.get("/v1/models", headers=extra_headers)
            assert res.status_code == 401
            assert res.json()["error"]["code"] == "auth_required"


class TestThreeCredentialTypes:
    """x-api-key, Authorization: Bearer, and session cookie must all succeed, streaming included."""

    def _mint_session_cookie(self, client: TestClient) -> str:
        login = client.post(
            "/login",
            json={"api_key": TEST_KEY},
            headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
        )
        assert login.status_code == 200, login.text
        token = login.cookies.get(SESSION_COOKIE_NAME)
        assert token
        assert token != TEST_KEY
        assert TEST_KEY not in login.headers.get("set-cookie", "")
        return token

    @pytest.mark.parametrize("cred_kind", ["x_api_key", "bearer", "cookie"])
    def test_credential_succeeds_for_discovery_non_streaming_and_sse_streaming(
        self, app, monkeypatch: pytest.MonkeyPatch, cred_kind: str
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        with TestClient(app, raise_server_exceptions=False) as c:
            headers: dict[str, str] = {}
            if cred_kind == "x_api_key":
                headers["x-api-key"] = TEST_KEY
            elif cred_kind == "bearer":
                headers["Authorization"] = f"Bearer {TEST_KEY}"
            else:
                self._mint_session_cookie(c)
                headers["Origin"] = "http://testserver"

            models_res = c.get("/v1/models", headers=headers)
            assert models_res.status_code == 200
            assert len(models_res.json()["data"]) >= 1

            index_res = c.get("/", headers=headers)
            assert index_res.status_code == 200

            non_stream = c.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "test-mlx-model",
                    "max_tokens": 16,
                    "stream": False,
                    "messages": [{"role": "user", "content": "Say hello"}],
                },
            )
            assert non_stream.status_code == 200
            blocks = non_stream.json()["content"]
            assert "".join(b["text"] for b in blocks if b["type"] == "text") == "Hello, world!"

            with c.stream(
                "POST",
                "/v1/messages",
                headers=headers,
                json={
                    "model": "test-mlx-model",
                    "max_tokens": 16,
                    "stream": True,
                    "messages": [{"role": "user", "content": "Stream hello"}],
                },
            ) as stream_res:
                assert stream_res.status_code == 200
                raw_sse = "".join(stream_res.iter_text())
            assert "event: message_start" in raw_sse
            assert "Hello" in raw_sse and "world!" in raw_sse
            assert "event: message_stop" in raw_sse

    def test_cookie_flags_on_loopback_http_vs_proxied_https_and_logout_revocation(
        self, app, mock_router, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        monkeypatch.setattr(
            mock_router.app_config,
            "allowed_hosts",
            ["testserver", "heylook.lan.example"],
        )

        # 1. Plain HTTP loopback (http://127.0.0.1:42193): HttpOnly + SameSite=Strict, NO Secure.
        with TestClient(
            app, base_url="http://127.0.0.1:42193", raise_server_exceptions=False
        ) as local_c:
            res_http = local_c.post(
                "/login",
                data={"api_key": TEST_KEY},
                headers={"Origin": "http://127.0.0.1:42193"},
                follow_redirects=False,
            )
            assert res_http.status_code == 303
            sc_http = res_http.headers["set-cookie"]
            assert "HttpOnly" in sc_http
            assert "SameSite=Strict" in sc_http
            assert "Domain=" not in sc_http
            assert "Secure" not in sc_http

            token = local_c.cookies.get(SESSION_COOKIE_NAME)
            assert token and token != TEST_KEY
            authed = local_c.get("/v1/models")
            assert authed.status_code == 200
            assert authed.headers.get("x-heylook-session") == "1"

            # Logout revokes server-side token AND clears cookie.
            logout = local_c.post(
                "/logout",
                headers={"Origin": "http://127.0.0.1:42193", "Accept": "application/json"},
            )
            assert logout.status_code == 200
            assert "Max-Age=0" in logout.headers["set-cookie"]
            assert not get_session_store().verify(token, TEST_KEY)

            # Replaying the revoked token must fail immediately with 401.
            replay = local_c.get("/v1/models", headers={"Cookie": f"{SESSION_COOKIE_NAME}={token}"})
            assert replay.status_code == 401

        # 2. Proxied HTTPS (reverse proxy sets X-Forwarded-Proto: https): MUST include Secure.
        with TestClient(
            app, base_url="http://heylook.lan.example", raise_server_exceptions=False
        ) as https_c:
            res_https = https_c.post(
                "/login",
                json={"api_key": TEST_KEY},
                headers={
                    "Origin": "https://heylook.lan.example",
                    "X-Forwarded-Proto": "https",
                },
            )
            assert res_https.status_code == 200
            sc_https = res_https.headers["set-cookie"]
            assert "HttpOnly" in sc_https
            assert "SameSite=Strict" in sc_https
            assert "Secure" in sc_https
            assert "Domain=" not in sc_https

    def test_key_rotation_invalidates_existing_sessions(
        self, app, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        with TestClient(app, raise_server_exceptions=False) as c:
            login = c.post(
                "/login",
                json={"api_key": TEST_KEY},
                headers={"Origin": "http://testserver"},
            )
            assert login.status_code == 200
            assert c.get("/v1/models").status_code == 200

            monkeypatch.setenv("HEYLOOK_API_KEY", ROTATED_KEY)
            after = c.get("/v1/models")
            assert after.status_code == 401


class TestCrossOriginCookieProtection:
    """State-changing cookie requests must refuse cross-origin and sibling-subdomain callers."""

    @pytest.mark.parametrize(
        "bad_headers",
        [
            pytest.param(
                {"Origin": "https://other.lan.example", "Sec-Fetch-Site": "same-site", "X-Forwarded-Proto": "https"},
                id="sibling_subdomain_same_site_rejected",
            ),
            pytest.param(
                {"Origin": "http://heylook.lan.example:8080"},
                id="cross_port_origin_rejected",
            ),
            pytest.param(
                {"Origin": "null", "Sec-Fetch-Site": "cross-site"},
                id="null_origin_rejected",
            ),
            pytest.param(
                {"Sec-Fetch-Site": "cross-site"},
                id="sec_fetch_site_cross_site_rejected",
            ),
            pytest.param(
                {"Origin": "http://heylook.lan.example", "X-Forwarded-Proto": "https"},
                id="https_to_http_scheme_downgrade_rejected",
            ),
            pytest.param(
                {},
                id="missing_both_origin_and_sec_fetch_site_rejected",
            ),
        ],
    )
    def test_cross_origin_cookie_post_is_refused_with_403(
        self,
        app,
        mock_router,
        monkeypatch: pytest.MonkeyPatch,
        bad_headers: dict[str, str],
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        monkeypatch.setattr(
            mock_router.app_config,
            "allowed_hosts",
            ["testserver", "heylook.lan.example"],
        )
        with TestClient(
            app, base_url="https://heylook.lan.example", raise_server_exceptions=False
        ) as c:
            login = c.post(
                "/login",
                json={"api_key": TEST_KEY},
                headers={
                    "Origin": "https://heylook.lan.example",
                    "X-Forwarded-Proto": "https",
                },
            )
            assert login.status_code == 200
            assert c.cookies.get(SESSION_COOKIE_NAME)

            res = c.post(
                "/v1/messages",
                headers=bad_headers,
                json={
                    "model": "test-mlx-model",
                    "max_tokens": 8,
                    "stream": False,
                    "messages": [{"role": "user", "content": "csrf"}],
                },
            )
            assert res.status_code == 403
            assert res.json()["error"]["code"] == "csrf_rejected"

    def test_loopback_cross_port_cookie_post_is_refused_with_403(
        self, app, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        with TestClient(
            app, base_url="http://127.0.0.1:42193", raise_server_exceptions=False
        ) as c:
            login = c.post(
                "/login",
                json={"api_key": TEST_KEY},
                headers={"Origin": "http://127.0.0.1:42193"},
            )
            assert login.status_code == 200

            # Same-origin loopback POST succeeds.
            ok = c.post(
                "/v1/messages",
                headers={"Origin": "http://127.0.0.1:42193"},
                json={
                    "model": "test-mlx-model",
                    "max_tokens": 8,
                    "stream": False,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert ok.status_code == 200

            # Another local app on 127.0.0.1:3000 shares SameSite cookies on 127.0.0.1;
            # Origin vs Host port check must reject it with 403.
            bad = c.post(
                "/v1/messages",
                headers={"Origin": "http://127.0.0.1:3000"},
                json={
                    "model": "test-mlx-model",
                    "max_tokens": 8,
                    "stream": False,
                    "messages": [{"role": "user", "content": "csrf"}],
                },
            )
            assert bad.status_code == 403
            assert bad.json()["error"]["code"] == "csrf_rejected"

    def test_cross_origin_login_post_is_refused_with_403(
        self, app, mock_router, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        monkeypatch.setattr(
            mock_router.app_config,
            "allowed_hosts",
            ["testserver", "heylook.lan.example"],
        )
        with TestClient(
            app, base_url="http://heylook.lan.example", raise_server_exceptions=False
        ) as c:
            res = c.post(
                "/login",
                json={"api_key": TEST_KEY},
                headers={"Origin": "https://other.lan.example", "Sec-Fetch-Site": "same-site"},
            )
            assert res.status_code == 403


class TestAdminTokenSecondFactorAndConfigVisibility:
    """HEYLOOK_ADMIN_TOKEN stays as an optional extra factor on admin routes; config shows state only."""

    def test_admin_config_shows_gate_state_never_the_key(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        res = client.get("/v1/admin/config", headers={"x-api-key": TEST_KEY})
        assert res.status_code == 200
        body = res.json()
        assert body["access"] == {
            "enabled": True,
            "source": "env",
            "source_detail": "HEYLOOK_API_KEY",
            "admin_token_enabled": False,
        }
        assert TEST_KEY not in res.text

    def test_admin_token_layers_behind_access_gate(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        monkeypatch.setenv("HEYLOOK_ADMIN_TOKEN", "extra-admin-secret")

        # 1. Admin token alone without access key -> 401 at outer gate.
        only_admin = client.get(
            "/v1/admin/config",
            headers={"X-Heylook-Admin-Token": "extra-admin-secret"},
        )
        assert only_admin.status_code == 401
        assert only_admin.json()["error"]["code"] == "auth_required"

        # 2. Access key alone -> inference/discovery allowed, admin routes 401.
        assert client.get("/v1/models", headers={"x-api-key": TEST_KEY}).status_code == 200
        missing_second = client.get("/v1/admin/config", headers={"x-api-key": TEST_KEY})
        assert missing_second.status_code == 401
        assert "X-Heylook-Admin-Token" in missing_second.json()["detail"]

        # 3. Both factors present -> admin routes succeed.
        both = client.get(
            "/v1/admin/config",
            headers={
                "x-api-key": TEST_KEY,
                "X-Heylook-Admin-Token": "extra-admin-secret",
            },
        )
        assert both.status_code == 200
        assert both.json()["access"]["admin_token_enabled"] is True
        assert TEST_KEY not in both.text
        assert "extra-admin-secret" not in both.text


class TestAlwaysOnOriginAndFramingGuards:
    """Independently of the API key, state-changing cross-origin/same-site requests 403 and CSP frame-ancestors is sent."""

    @pytest.mark.parametrize(
        "method, path, body",
        [
            ("POST", "/v1/data/clear", None),
            ("POST", "/v1/models/test-mlx-model/load", None),
            ("POST", "/v1/admin/models/test-mlx-model/unload", None),
            ("POST", "/v1/cache/clear", {}),
            ("POST", "/v1/admin/models/test-mlx-model/reload", {}),
            ("PUT", "/v1/admin/config", {"observability_level": "off"}),
            ("PATCH", "/v1/admin/models/test-mlx-model", {"config": {}}),
            ("DELETE", "/v1/requests/req-1", None),
            (
                "POST",
                "/v1/messages",
                {
                    "model": "test-mlx-model",
                    "max_tokens": 8,
                    "stream": False,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ),
        ],
    )
    @pytest.mark.parametrize(
        "bad_headers",
        [
            pytest.param(
                {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
                id="cross_site_tab_to_loopback",
            ),
            pytest.param(
                {"Origin": "https://other.lan.example", "Sec-Fetch-Site": "same-site"},
                id="same_site_sibling_subdomain",
            ),
            pytest.param(
                {"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "same-site"},
                id="loopback_cross_port",
            ),
            pytest.param(
                {"Origin": "null"},
                id="null_origin_alone",
            ),
            pytest.param(
                {"Sec-Fetch-Site": "cross-site"},
                id="sec_fetch_site_cross_site_alone",
            ),
            pytest.param(
                {"Sec-Fetch-Site": "same-site"},
                id="sec_fetch_site_same_site_alone",
            ),
            pytest.param(
                {"Origin": "https://evil.example", "X-Forwarded-Host": "evil.example"},
                id="unlisted_forwarded_host_spoof",
            ),
        ],
    )
    def test_state_changing_requests_refused_without_api_key_when_cross_origin_or_same_site(
        self,
        app,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        path: str,
        body: dict | None,
        bad_headers: dict[str, str],
    ):
        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", "")
        monkeypatch.delenv("HEYLOOK_ADMIN_TOKEN", raising=False)

        with TestClient(
            app, base_url="http://127.0.0.1:42193", raise_server_exceptions=False
        ) as c:
            from heylook_llm.auth import _CSP_APP

            res = c.request(method, path, headers=bad_headers, json=body)
            assert res.status_code == 403, f"{method} {path} with {bad_headers} -> {res.status_code}"
            assert res.json()["error"]["code"] == "csrf_rejected"
            assert res.headers.get("content-security-policy") == _CSP_APP.decode("latin-1")
            assert "frame-ancestors 'self'" in res.headers.get("content-security-policy", "")

    def test_same_origin_ui_tailscale_serve_and_cli_succeed_with_key_and_admin_token_unset(
        self, app, mock_router, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", "")
        monkeypatch.delenv("HEYLOOK_ADMIN_TOKEN", raising=False)

        with TestClient(
            app,
            base_url="http://127.0.0.1:42193",
            client=("127.0.0.1", 50000),
            raise_server_exceptions=False,
        ) as c:
            # 1. Same-origin loopback frontend works on admin routes with no admin token.
            same_origin = {
                "Origin": "http://127.0.0.1:42193",
                "Sec-Fetch-Site": "same-origin",
            }
            assert c.post("/v1/data/clear", headers=same_origin).status_code == 200
            assert c.post("/v1/cache/clear", headers=same_origin, json={}).status_code == 200

            # 2. Non-browser CLI (no Origin, no Sec-Fetch-Site) works unchanged.
            assert c.post("/v1/data/clear").status_code == 200

            # 3. `tailscale serve` rewrites Host to 127.0.0.1:42193 and passes X-Forwarded-Host:
            #    refused with an allowed_hosts hint until listed, then accepted; sibling .ts.net
            #    nodes remain refused (403).
            ts_headers = {
                "Origin": "https://node.tailnet.example",
                "Sec-Fetch-Site": "same-origin",
                "X-Forwarded-Host": "node.tailnet.example",
                "X-Forwarded-Proto": "https",
            }
            unlisted = c.post("/v1/data/clear", headers=ts_headers)
            assert unlisted.status_code == 403
            assert "allowed_hosts" in unlisted.json()["detail"]

            monkeypatch.setattr(
                mock_router.app_config,
                "allowed_hosts",
                ["testserver", "node.tailnet.example"],
            )
            listed = c.post("/v1/data/clear", headers=ts_headers)
            assert listed.status_code == 200

            sibling_ts = {
                "Origin": "https://other-node.tailnet.example",
                "Sec-Fetch-Site": "same-site",
                "X-Forwarded-Host": "node.tailnet.example",
                "X-Forwarded-Proto": "https",
            }
            assert c.post("/v1/data/clear", headers=sibling_ts).status_code == 403

    def test_csp_frame_ancestors_self_is_sent_on_every_response_with_and_without_key(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", "")

        from heylook_llm.auth import _CSP_APP
        expected_csp = _CSP_APP.decode("latin-1")

        for path in ("/", "/js/app.js", "/health", "/v1/models", "/missing-route"):
            res = client.get(path)
            assert res.headers.get("content-security-policy") == expected_csp, path
            assert "frame-ancestors 'self'" in res.headers.get("content-security-policy", ""), path
            assert res.headers.get("x-frame-options") == "SAMEORIGIN", path
            assert res.headers.get("x-content-type-options") == "nosniff", path
            assert res.headers.get("referrer-policy") == "same-origin", path

        rebound = client.get("/v1/models", headers={"Host": "rebind.attacker.example:8000"})
        assert rebound.status_code == 403
        assert rebound.headers.get("content-security-policy") == "frame-ancestors 'self'"
        assert rebound.headers.get("x-content-type-options") == "nosniff"
        assert rebound.headers.get("referrer-policy") == "same-origin"

        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        for path, hdrs in (
            ("/", {"Accept": "text/html"}),
            ("/login", {}),
            ("/v1/models", {}),
            ("/v1/models", {"x-api-key": TEST_KEY}),
        ):
            res = client.get(path, headers=hdrs)
            assert res.headers.get("content-security-policy") == expected_csp, path
            assert "frame-ancestors 'self'" in res.headers.get("content-security-policy", ""), path
            assert res.headers.get("x-frame-options") == "SAMEORIGIN", path
            assert res.headers.get("x-content-type-options") == "nosniff", path
            assert res.headers.get("referrer-policy") == "same-origin", path

    def test_login_rate_limits_repeated_failures_with_429(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        from heylook_llm.auth import LOGIN_RATE_LIMIT_MAX_FAILURES

        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)
        hdrs = {"Origin": "http://testserver", "Accept": "application/json"}
        for _ in range(LOGIN_RATE_LIMIT_MAX_FAILURES):
            r = client.post("/login", headers=hdrs, json={"api_key": "wrong-key"})
            assert r.status_code == 401

        throttled = client.post("/login", headers=hdrs, json={"api_key": TEST_KEY})
        assert throttled.status_code == 429
        assert int(throttled.headers["retry-after"]) >= 1
        assert throttled.json()["error"]["code"] == "login_rate_limited"

    def test_login_preserves_safe_next_path_and_rejects_open_redirects(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", TEST_KEY)

        # Inline 401 login page at /loom embeds hidden next=/loom for no-JS fallback.
        inline_401 = client.get("/loom", headers={"Accept": "text/html"})
        assert inline_401.status_code == 401
        assert 'name="next" value="/loom"' in inline_401.text

        # GET /login?next=/loom embeds hidden next=/loom; unsafe next is dropped.
        login_loom = client.get("/login?next=/loom")
        assert login_loom.status_code == 200
        assert 'name="next" value="/loom"' in login_loom.text

        login_evil = client.get("/login?next=https://evil.example/steal")
        assert login_evil.status_code == 200
        assert 'name="next"' not in login_evil.text

        # Failed form POST preserves next=/loom in re-rendered HTML.
        bad_form = client.post(
            "/login",
            data={"api_key": "wrong-key", "next": "/loom"},
            headers={"Origin": "http://testserver", "Accept": "text/html"},
            follow_redirects=False,
        )
        assert bad_form.status_code == 401
        assert 'name="next" value="/loom"' in bad_form.text

        # Valid form POST redirects 303 to /loom.
        ok_form = client.post(
            "/login",
            data={"api_key": TEST_KEY, "next": "/loom"},
            headers={"Origin": "http://testserver", "Accept": "text/html"},
            follow_redirects=False,
        )
        assert ok_form.status_code == 303
        assert ok_form.headers["location"] == "/loom"

        # Already-authenticated GET /login?next=/loom redirects straight to /loom.
        already_in = client.get("/login?next=/loom", follow_redirects=False)
        assert already_in.status_code == 303
        assert already_in.headers["location"] == "/loom"

        # Open redirect attempt on form POST falls back to /.
        evil_form = client.post(
            "/login",
            data={"api_key": TEST_KEY, "next": "//evil.example/pwn"},
            headers={"Origin": "http://testserver", "Accept": "text/html"},
            follow_redirects=False,
        )
        assert evil_form.status_code == 303
        assert evil_form.headers["location"] == "/"

        # JSON POST /login echoes validated next=/loom.
        ok_json = client.post(
            "/login",
            json={"api_key": TEST_KEY, "next": "/loom"},
            headers={"Origin": "http://testserver", "Accept": "application/json"},
        )
        assert ok_json.status_code == 200
        assert ok_json.json() == {"status": "ok", "next": "/loom"}


    def test_misconfigured_key_reaches_login_503_html_and_fails_closed(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path
    ):
        """FB-70: /login reaches auth_api's fail-closed 503 HTML/JSON handlers while API stays JSON 503."""
        bad_key_file = tmp_path / "api_key"
        bad_key_file.write_text("secret-key-value\n", encoding="utf-8")
        bad_key_file.chmod(0o644)  # group/other readable -> AccessGate must fail closed
        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(bad_key_file))

        api_res = client.get("/v1/models")
        assert api_res.status_code == 503
        assert api_res.json()["error"]["code"] == "auth_misconfigured"

        login_get = client.get("/login")
        assert login_get.status_code == 503
        assert "text/html" in login_get.headers["content-type"]
        assert "misconfigured" in login_get.text.lower()

        login_post = client.post(
            "/login",
            json={"api_key": "secret-key-value"},
            headers={"Origin": "http://testserver", "Accept": "application/json"},
        )
        assert login_post.status_code == 503
        assert "misconfigured" in login_post.json()["detail"].lower()
