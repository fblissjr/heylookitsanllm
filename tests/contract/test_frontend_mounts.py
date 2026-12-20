# tests/contract/test_frontend_mounts.py
#
# The frontend is served at / (v1.79.76). It is the only frontend, so it no
# longer carries a version in its path -- /v3 went the way /v2 did.
#
# The contract that replaced the SPA fallback: an unknown path 404s. The app
# routes on the hash, so the server never sees a deep route and has nothing to
# fall back FOR; serving index.html for anything unmatched would have destroyed
# 404 for the whole API surface behind it.






def test_index_served_at_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert '<base href="/">' in r.text


def test_loom_routes_redirect_into_unified_applet_shell(client):
    for path in ("/loom", "/loom.html"):
        r = client.get(path, follow_redirects=False)
        assert r.status_code == 307, path
        assert r.headers.get("location") == "/#/loom", path
        h = client.head(path, follow_redirects=False)
        assert h.status_code == 307, path
        assert h.headers.get("location") == "/#/loom", path
    assert client.get("/applets/loom/weave.js").status_code == 200
    assert client.get("/applets/loom/loom.css").status_code == 200


def test_applet_discovery_and_mounts(client):
    r = client.get("/v1/ui/applets")
    assert r.status_code == 200
    assert r.headers.get("cache-control") == "no-cache"
    applets = r.json()["applets"]
    ids = [a["id"] for a in applets]
    for expected in ("chat", "loom", "audio", "anatomy", "embeddings", "presets", "models", "perf"):
        assert expected in ids, ids

    # Ordering: create -> inspect -> system.
    groups = [a["group"] for a in applets]
    order_rank = {"create": 0, "inspect": 1, "system": 2}
    ranks = [order_rank[g] for g in groups]
    assert ranks == sorted(ranks), f"applets not sorted by group: {groups}"

    # Every discovered applet entry & stylesheet must actually be served.
    for a in applets:
        entry = client.get(a["entry"])
        assert entry.status_code == 200, a["entry"]
        assert entry.headers.get("cache-control") == "no-cache", a["entry"]
        for style in a["styles"]:
            st = client.get(style)
            assert st.status_code == 200, style

    # Core modules & layered CSS are mounted cleanly, and traversal/NUL fail 404.
    for path in ("/core/shell.js", "/core/applet.js", "/core/drawer.js", "/core/switcher.js",
                 "/css/tokens.css", "/css/primitives.css", "/css/shell.css"):
        res = client.get(path)
        assert res.status_code == 200, path
        assert client.head(path).status_code == 200, path
    for bad in ("/core/%2e%2e/%2e%2e/pyproject.toml", "/applets/%2e%2e/%2e%2e/pyproject.toml",
                "/core/%00shell.js", "/applets/%00chat/index.js"):
        assert client.get(bad).status_code == 404, bad


def test_api_docs_page_loads_nothing_from_another_origin(client):
    """/docs is our page over vendored files, under the app's own CSP.

    FastAPI's built-in /docs and /redoc load their scripts from a CDN and start
    them from an inline <script>, which is why those paths once had a weaker
    Content-Security-Policy than every other route. Switching the built-ins
    back on, or adding a CDN tag or an inline script to the page, fails here.
    """
    import re

    from heylook_llm.api import app
    from heylook_llm.auth import _CSP_APP

    assert app.docs_url is None and app.redoc_url is None
    assert client.get("/redoc").status_code == 404
    assert client.get("/docs/oauth2-redirect").status_code == 404

    r = client.get("/docs")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert r.headers["content-security-policy"] == _CSP_APP.decode("latin-1")
    assert client.head("/docs").status_code == 200

    html = r.text
    assert "//" not in html, "an absolute or protocol-relative URL"
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, flags=re.S)
    assert scripts, "the page loads no script at all"
    for attrs, body in scripts:
        assert "src=" in attrs and not body.strip(), f"inline script: {body[:60]!r}"
    refs = re.findall(r"""(?:src|href)=["']([^"']+)["']""", html)
    assert any("swagger-ui-bundle.js" in ref for ref in refs)
    for ref in refs:
        assert ref.startswith("/") and client.get(ref).status_code == 200, ref


def test_asset_served(client):
    r = client.get("/js/app.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"]


def test_favicon_is_a_file_not_a_data_uri(client):
    """The icon must be a fetchable path, and index.html must reference it.

    It used to be an inline `data:image/svg+xml,...` href. A client on the
    owner's network asked this server for `/>data:image/svg+xml,...` on every
    page load -- the href verbatim with a `>` glued on, resolved against
    `<base href="/">` because `>data` is not a scheme (measured 2026-09-06:
    byte-for-byte `"/>" + href`). Our markup was well-formed, so no change to
    it could fix their parser; removing the data URI removes what they choked
    on. Both halves are asserted because either alone passes while broken: a
    served file nothing links to, or a link to a path that 404s.
    """
    assert 'href="icon.svg"' in client.get("/").text
    r = client.get("/icon.svg")
    assert r.status_code == 200
    assert "svg" in r.headers["content-type"]
    assert "data:" not in client.get("/").text
    # Asked for by convention on a response naming no icon (a JSON error).
    assert client.get("/favicon.ico").content == r.content


def test_unknown_paths_404(client):
    """No SPA fallback: this is what keeps 404 meaningful for the API.

    With a fallback, a typo'd API path answers 200 with a web page, which is
    the silent failure the whole design avoids. `/some/deep/route` stands in
    for a hash-routed URL the server never actually sees.
    """
    for path in ("/some/deep/route", "/v1/mesages", "/nope.js"):
        assert client.get(path).status_code == 404, path


def test_the_frontend_routes_do_not_shadow_the_api(client):
    """One table, because the claim is a property: mounting the frontend at /
    must not change how the API answers ANYTHING it does not serve.

    A `/{rest:path}` catch-all broke exactly this and no check could see it.
    Matching every path means starlette always finds a partial match, so
    `redirect_slashes` never fires and a method mismatch reports 405 instead of
    404 -- measured, not theorised: `POST /v1/messages/` went from 307->200 to
    405 Method Not Allowed, which breaks any client that builds URLs by
    concatenation. Serving the tree's real shape (/, /js, /css) instead keeps
    all of it intact.
    """
    # A trailing slash still redirects into the real route. 405 here means the
    # catch-all is back; the 422 is that route rejecting an empty body, which
    # is the point -- it was REACHED.
    assert client.post("/v1/messages/", json={}).status_code != 405

    # Unknown paths are 404 on every method, not 405.
    assert client.post("/v1/mesages", json={}).status_code == 404
    assert client.delete("/v1/requests/definitely-not-a-request").status_code == 404

    # A NUL byte is a bad path like any other, not an unhandled ValueError.
    # resolve() raises before is_file() (which swallows it) can refuse it.
    assert client.get("/%00").status_code == 404
    assert client.get("/js/%00app.js").status_code == 404

    # HEAD works on the entry point: uptime monitors probe with it, and
    # FastAPI's APIRoute does not add it implicitly the way starlette's does.
    assert client.head("/").status_code == 200

    # Only the app's own asset directories are the web root. DESIGN.md and
    # PRIMITIVES.md sit in frontend/ and a catch-all served them at root.
    assert client.get("/DESIGN.md").status_code == 404
    assert client.get("/PRIMITIVES.md").status_code == 404
    assert client.get("/js/app.js").status_code == 200
    assert client.get("/css/app.css").status_code == 200

    # The API and the docs still win over the frontend routes, which are
    # registered after every router, so ordering alone protects these. Pinned
    # because the protection is positional, and a route added below would be
    # shadowed with no error. `/v1/models` (exact GET) also shares a prefix
    # with `/v1/models/{id}/load` (POST with extra segments); that route must
    # not shadow the listing every client discovers ids from.
    assert client.get("/openapi.json").status_code == 200
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    assert isinstance(resp.json()["data"], list)


def test_assets_are_revalidated(client):
    # No build step and unhashed URLs, so a cached module is only ever
    # invalidated by revalidation. Drop this header and browsers fall back to
    # HEURISTIC freshness (~10% of the file's age), which serves rarely-edited
    # modules stale for hours while their frequently-edited callers refetch --
    # a mixed-version frontend whose symptom is "X is not a function".
    for path in ("/", "/index.html", "/js/preset-bar.js"):
        r = client.get(path)
        assert r.headers.get("cache-control") == "no-cache", path


def test_version_pinned_vendor_assets_are_immutable(client):
    """SHA-pinned vendor bundles with matching ?v=<version> skip cold-wake
    revalidation on iOS Safari while unversioned or stale-version queries stay no-cache."""
    import json
    from pathlib import Path

    manifest = json.loads(
        (Path(__file__).resolve().parents[2] / "frontend" / "js" / "vendor" / "vendor.json").read_text(
            encoding="utf-8"
        )
    )
    for entry in manifest["packages"].values():
        dest = entry["dest"]
        ver = entry["version"]
        pinned = client.get(f"/js/vendor/{dest}?v={ver}")
        assert pinned.status_code == 200
        assert pinned.headers.get("cache-control") == "public, max-age=31536000, immutable", dest

        unversioned = client.get(f"/js/vendor/{dest}")
        assert unversioned.status_code == 200
        assert unversioned.headers.get("cache-control") == "no-cache", dest

        mismatched = client.get(f"/js/vendor/{dest}?v=0.0.0")
        assert mismatched.status_code == 200
        assert mismatched.headers.get("cache-control") == "no-cache", dest


def test_index_html_modulepreloads_resolve_and_match_vendor_versions(client):
    import json
    import re
    from pathlib import Path

    html = client.get("/").text
    hrefs = re.findall(r"""<link\s+rel=["']modulepreload["']\s+href=["']([^"']+)["']""", html)
    assert hrefs, "index.html declares no modulepreload entries"

    manifest = json.loads(
        (Path(__file__).resolve().parents[2] / "frontend" / "js" / "vendor" / "vendor.json").read_text(
            encoding="utf-8"
        )
    )
    vendor_versions = {entry["dest"]: entry["version"] for entry in manifest["packages"].values()}

    for href in hrefs:
        resp = client.get(f"/{href}")
        assert resp.status_code == 200, f"broken modulepreload: {href}"
        if href.startswith("js/vendor/"):
            path_part, _, query = href.partition("?")
            dest = path_part.removeprefix("js/vendor/")
            expected_v = vendor_versions[dest]
            assert query == f"v={expected_v}", f"vendor modulepreload {href} does not match v={expected_v}"
            assert resp.headers.get("cache-control") == "public, max-age=31536000, immutable", href


def test_path_traversal_is_refused(client):
    """%2e%2e decodes to ".." -- and this now matters more than it used to.

    Under apps/heylook-frontend-v3/, `../pyproject.toml` resolved to
    apps/pyproject.toml, which does not exist, so is_file() refused it and the
    is_relative_to guard was never the thing doing the work. From frontend/ at
    the repo root it resolves to the REAL pyproject.toml, so the guard is now
    the only thing between this request and that file.
    """
    for path in ("/%2e%2e/pyproject.toml", "/js/%2e%2e/%2e%2e/pyproject.toml"):
        r = client.get(path)
        assert r.status_code == 404, path
        assert "[project]" not in r.text, path


def test_revalidation_costs_no_body(client):
    # The other half of no-cache. Revalidating is only cheap if an unchanged
    # asset answers 304; starlette's FileResponse sets an etag but has no
    # conditional branch of its own (only StaticFiles does), so every
    # revalidation used to be answered with the whole file -- 427KB per load,
    # which is a half-megabyte transfer every time a phone reloads a tab iOS
    # evicted. Together with the test above: always revalidate, never resend.
    first = client.get("/js/app.js")
    etag = first.headers.get("etag")
    assert etag, "no etag to revalidate against"
    again = client.get("/js/app.js", headers={"if-none-match": etag})
    assert again.status_code == 304
    assert not again.content
    # A stale validator must still get the body.
    stale = client.get("/js/app.js", headers={"if-none-match": '"not-the-etag"'})
    assert stale.status_code == 200
    assert stale.content


def test_text_assets_are_compressed(client):
    # Compression lives in the frontend handler, scoped to static assets.
    # There is no "no GZipMiddleware" pin: starlette (1.7) already excludes
    # text/event-stream from that middleware, so the SSE hazard it guarded
    # is gone.
    gz = client.get("/core/shell.js", headers={"accept-encoding": "gzip"})
    assert gz.headers.get("content-encoding") == "gzip"
    assert "accept-encoding" in gz.headers.get("vary", "").lower()
    plain = client.get("/core/shell.js", headers={"accept-encoding": "identity"})
    assert plain.headers.get("content-encoding") is None
    # Both spellings must deliver the same bytes.
    assert gz.content == plain.content


def test_home_screen_app_files_are_served_and_linked(client):
    """The manifest and the touch icon are the two top-level assets the Home
    Screen app needs (plan_dark_mode.md Phase 3); with no catch-all each has
    its own route, and index.html must link both or iOS never asks. The
    manifest's icon list is read back rather than retyped, so an icon it names
    must be fetchable; its colours must be hex, which is what a manifest takes.
    """
    html = client.get("/").text
    assert 'rel="manifest" href="manifest.json" crossorigin="use-credentials"' in html
    assert 'rel="apple-touch-icon" href="apple-touch-icon.png"' in html
    r = client.get("/manifest.json")
    assert r.status_code == 200
    manifest = r.json()
    assert manifest["display"] == "standalone"
    assert manifest["start_url"].startswith("/#/")
    for key in ("background_color", "theme_color"):
        assert manifest[key].startswith("#") and len(manifest[key]) == 7, key
    for icon in manifest["icons"]:
        got = client.get(icon["src"])
        assert got.status_code == 200, icon["src"]
        assert got.headers["content-type"] == icon["type"], icon["src"]
    assert client.get("/apple-touch-icon.png").headers["content-type"] == "image/png"
