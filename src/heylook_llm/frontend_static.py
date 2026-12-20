# src/heylook_llm/frontend_static.py
"""Static file serving for the frontend, mounted at `/`.

Extracted from api.py in v1.79.77. It was sanctioned there -- AGENTS.md names
the static server as legitimate app-assembly content -- but it was ~100 of that
file's ~425 lines and the only substantial logic in a module whose job is
wiring. It also carries invariants bought with real bugs, which deserve
somewhere to be read.

NO SPA FALLBACK, and that is load-bearing rather than an omission. The app
routes on the HASH (`#/chat`), so the server only ever sees `/` and real asset
paths -- there are no deep server-side routes to fall back FOR. Serving
index.html for anything unmatched would instead destroy 404 for the whole API
behind it: a typo'd `/v1/mesages` would answer 200 with a web page. So an
unknown path 404s, which also gives `/v3` and `/v2` their "this mount is gone"
answer for free, with no special-case route. If the frontend ever moves to the
History API, this decision has to be revisited along with it.

The other invariants, in one place:

* every asset REVALIDATES (`no-cache`). With no build step and no content
  hashes in the URLs, a cached module can only be invalidated by revalidation;
  without the header a browser applies HEURISTIC freshness (~10% of the file's
  age) and skips the request, silently mixing module versions -- frequently
  edited files refetch while rarely edited ones serve stale for hours, and the
  symptom is "X is not a function".
* revalidating costs a header round trip, not a body. Starlette's FileResponse
  sets an etag but has no conditional branch (only StaticFiles does), so every
  revalidation used to be answered with the whole file -- 427KB across 22
  assets per load. Free on localhost, right up until the client is a phone:
  iOS discards backgrounded tabs and reloads the document, making it a
  half-megabyte transfer per wake-from-eviction.
* the etag differs per content-coding and `vary` is set on EVERY exit,
  including the 304. One etag across both representations lets a shared cache
  answer an identity request with a gzip body.
* compression is per request, uncached. The handlers are sync, so gzip runs in
  anyio's threadpool, off the event loop that delivers SSE tokens; a
  revalidated asset is a 304 and compresses nothing. The in-memory cache that
  used to sit here was removed in v2.0.168: a hit was byte-identical to a miss,
  it saved only a cold load's compression, and it had already cost two bugs
  (wholesale eviction, then a threadpool race on its dict).
"""

from __future__ import annotations

import gzip as _gzip
import hashlib as _hashlib
import json as _json
import logging
import pathlib as _pathlib
import re as _re
from email.utils import formatdate as _formatdate
from mimetypes import guess_type
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response

FRONTEND_DIR = (_pathlib.Path(__file__).resolve().parent.parent.parent / "frontend").resolve()

_NO_CACHE = {"Cache-Control": "no-cache"}
_IMMUTABLE_CACHE = {"Cache-Control": "public, max-age=31536000, immutable"}
_VENDOR_DIR = (FRONTEND_DIR / "js" / "vendor").resolve()
_VENDOR_MANIFEST = _VENDOR_DIR / "vendor.json"
_vendor_versions_cache: tuple[float, dict[str, str]] | None = None
# Text assets only, and only above the size where a round trip dominates.
_GZIP_TYPES = (".js", ".mjs", ".css", ".html", ".json", ".svg")
_GZIP_MIN = 1024


def _vendor_versions() -> dict[str, str]:
    """Map vendored filename -> pinned version from vendor.json (mtime-cached)."""
    global _vendor_versions_cache
    try:
        mtime = _VENDOR_MANIFEST.stat().st_mtime
    except OSError:
        return {}
    if _vendor_versions_cache is not None and _vendor_versions_cache[0] == mtime:
        return _vendor_versions_cache[1]
    try:
        raw = _json.loads(_VENDOR_MANIFEST.read_text(encoding="utf-8"))
        mapping = {
            str(entry["dest"]): str(entry["version"])
            for entry in (raw.get("packages") or {}).values()
            if isinstance(entry, dict) and entry.get("dest") and entry.get("version")
        }
    except (OSError, ValueError):
        mapping = {}
    _vendor_versions_cache = (mtime, mapping)
    return mapping


def _cache_headers_for(path: _pathlib.Path, request: Request) -> dict[str, str]:
    if path.is_relative_to(_VENDOR_DIR):
        expected = _vendor_versions().get(path.name)
        if expected and request.query_params.get("v") == expected:
            return _IMMUTABLE_CACHE
    return _NO_CACHE

_APPLET_ID_RE = _re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_APPLET_GROUP_ORDER = {"create": 0, "inspect": 1, "system": 2}
_APPLET_LAYOUTS = frozenset(("workspace", "canvas", "document"))


def _safe_applet_asset(applet_dir: _pathlib.Path, rel: Any, *, suffix: str) -> str | None:
    """Validate an applet-relative asset path stays inside ``applet_dir`` and exists."""
    if not isinstance(rel, str):
        return None
    cleaned = rel.strip().lstrip("./")
    if not cleaned or cleaned.startswith("/") or ".." in _pathlib.PurePosixPath(cleaned).parts:
        return None
    if not cleaned.endswith(suffix):
        return None
    try:
        resolved = (applet_dir / cleaned).resolve()
        if resolved.is_relative_to(applet_dir) and resolved.is_file():
            return cleaned
    except (ValueError, OSError):
        return None
    return None


def discover_applets(frontend_dir: _pathlib.Path = FRONTEND_DIR) -> list[dict[str, Any]]:
    """Discover and validate self-contained applets under ``frontend/applets/*/manifest.json``."""
    applets_root = (frontend_dir / "applets").resolve()
    if not applets_root.is_dir():
        return []

    found: list[dict[str, Any]] = []
    for child in sorted(applets_root.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or not _APPLET_ID_RE.match(child.name):
            continue
        applet_dir = child.resolve()
        if not applet_dir.is_relative_to(applets_root):
            continue
        manifest_path = applet_dir / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            raw = _json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logging.warning("Skipping invalid applet manifest %s: %s", manifest_path, exc)
            continue
        if not isinstance(raw, dict):
            continue

        aid = str(raw.get("id") or "").strip()
        if aid != child.name or not _APPLET_ID_RE.match(aid):
            logging.warning("Skipping applet manifest with mismatched id %r in %s", aid, manifest_path)
            continue

        title = str(raw.get("title") or "").strip()
        group = str(raw.get("group") or "").strip().lower()
        layout = str(raw.get("layout") or "workspace").strip().lower()
        if not title or group not in _APPLET_GROUP_ORDER or layout not in _APPLET_LAYOUTS:
            logging.warning("Skipping applet %r with invalid title/group/layout", aid)
            continue

        entry_rel = _safe_applet_asset(applet_dir, raw.get("entry") or "./index.js", suffix=".js")
        if entry_rel is None:
            logging.warning("Skipping applet %r with missing or unsafe entry %r", aid, raw.get("entry"))
            continue

        styles_out: list[str] = []
        raw_styles = raw.get("styles") or []
        if isinstance(raw_styles, list):
            for s in raw_styles:
                s_rel = _safe_applet_asset(applet_dir, s, suffix=".css")
                if s_rel is not None:
                    styles_out.append(f"/applets/{aid}/{s_rel}")

        raw_caps = raw.get("requiresCapabilities") or []
        req_caps = [str(c).strip() for c in raw_caps if isinstance(c, str) and c.strip()] if isinstance(raw_caps, list) else []

        try:
            order = int(raw.get("order", 100))
        except (TypeError, ValueError):
            order = 100

        found.append(
            {
                "id": aid,
                "title": title,
                "short": str(raw.get("short") or title).strip(),
                "group": group,
                "order": order,
                "entry": f"/applets/{aid}/{entry_rel}",
                "styles": styles_out,
                "layout": layout,
                "keepAlive": bool(raw.get("keepAlive", False)),
                "requiresCapabilities": req_caps,
                "description": str(raw.get("description") or "").strip(),
            }
        )

    found.sort(key=lambda item: (_APPLET_GROUP_ORDER[item["group"]], item["order"], item["id"]))
    return found


def _asset_etag(stat_result) -> str:
    """Byte-identical to starlette's FileResponse etag (responses.py)."""
    base = f"{stat_result.st_mtime}-{stat_result.st_size}"
    return f'"{_hashlib.md5(base.encode(), usedforsecurity=False).hexdigest()}"'


def _file_response(path, request: Request):
    stat_result = path.stat()
    base_etag = _asset_etag(stat_result)
    wants_gzip = (path.suffix in _GZIP_TYPES
                  and stat_result.st_size >= _GZIP_MIN
                  and "gzip" in request.headers.get("accept-encoding", ""))
    # RFC 9110: distinct entity-tags per content-coding.
    etag = f'{base_etag[:-1]}-gzip"' if wants_gzip else base_etag
    # Vary on EVERY exit, not just the compressed one -- a 304 or an identity
    # 200 stored without it is the same cache-poisoning bug.
    headers = {**_cache_headers_for(path, request), "etag": etag, "vary": "accept-encoding"}

    if etag in [t.strip().removeprefix("W/")
                for t in request.headers.get("if-none-match", "").split(",")]:
        return Response(status_code=304, headers=headers)

    if wants_gzip:
        body = _gzip.compress(path.read_bytes(), compresslevel=6)
        return Response(
            content=body,
            media_type=guess_type(path.name)[0] or "application/octet-stream",
            headers={
                **headers,
                "last-modified": _formatdate(stat_result.st_mtime, usegmt=True),
                "content-encoding": "gzip",
            },
        )
    return FileResponse(path, stat_result=stat_result, headers=headers)


def _serve(path, request: Request):
    """One asset, or 404. Never raises."""
    try:
        resolved = path.resolve()
        # The guard is load-bearing NOW in a way it was not under apps/:
        # `../pyproject.toml` used to resolve to a path that did not exist, so
        # is_file() was what actually refused it. From frontend/ at the repo
        # root it resolves to the real file. `.resolve()` follows symlinks
        # BEFORE the check, which is the order that makes a symlink escape fail.
        if resolved.is_relative_to(FRONTEND_DIR) and resolved.is_file():
            return _file_response(resolved, request)
    except (ValueError, OSError):
        # A NUL byte in the path makes resolve() raise ValueError before
        # is_file() (which swallows it) ever runs -- `GET /%00` was answering
        # 500 with a traceback per request. A bad path is a 404 like any other.
        pass
    raise HTTPException(status_code=404, detail="Not found")


def mount_frontend(app: FastAPI) -> None:
    """Register the frontend's routes at `/`.

    NO CATCH-ALL, and that is deliberate. `@app.get("/{rest:path}")` matches
    every path, which means starlette ALWAYS finds a partial match and so:
    `redirect_slashes` never fires (`POST /v1/messages/` went from 307->200 to
    405 Method Not Allowed, a real break for any client that concatenates URLs)
    and unknown paths answer 405 instead of 404 on every non-GET method. Both
    were measured, not theorised. Serving the tree's actual shape -- `/` plus
    the two asset directories -- costs nothing here, because the app routes on
    the HASH so the server only ever sees those, and it keeps the whole API's
    404 and redirect behaviour untouched.

    It also means `frontend/DESIGN.md` is no longer served at the web root,
    which a catch-all exposed.

    A new TOP-LEVEL asset (an image, a manifest) needs a route added here. That
    is the price of not having a catch-all, and it is worth it.
    """
    if not FRONTEND_DIR.is_dir():
        # Loud, because the alternative is silence: the guard used to skip the
        # whole block, so a wrong path meant no frontend routes registered, no
        # error, and a server that starts clean while the UI 404s.
        logging.warning(
            "Frontend directory not found at %s -- no UI will be served. Every "
            "frontend route is skipped and / answers 404.", FRONTEND_DIR,
        )
        return

    # Plain `def`, not `async def`: these stat, read and gzip files, all of
    # which block. Starlette runs a sync handler in a threadpool, which is the
    # same reason the two admin routes that read model directories are sync --
    # the event loop here is the one delivering SSE tokens.
    #
    # HEAD as well as GET: `/` is the user-facing entry point now, and uptime
    # monitors probe with HEAD. FastAPI's APIRoute does not add it implicitly
    # the way starlette's Route does, so it answered 405.
    # `/index.html` as well as `/`: the catch-all served both, and dropping a
    # URL that used to work is a change nobody asked for.
    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    @app.api_route("/index.html", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_index(request: Request):
        return _serve(FRONTEND_DIR / "index.html", request)

    # The API reference: our own page over the vendored Swagger UI, not
    # FastAPI's built-in one (docs_url=None in api.py). The built-in page loads
    # its script and stylesheet from a CDN, on a floating version tag with no
    # integrity hash, and starts it from an inline <script>, so it needed a
    # weaker Content-Security-Policy than every other route. This one loads
    # only this server's files (js/vendor/, pinned by vendor.json) and runs
    # under the same policy as the app. There is no /redoc: it was a second
    # viewer of the same schema with a second CDN script.
    @app.api_route("/docs", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_api_docs(request: Request):
        return _serve(FRONTEND_DIR / "docs.html", request)

    @app.api_route("/loom", methods=["GET", "HEAD"], include_in_schema=False)
    @app.api_route("/loom.html", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_loom():
        return RedirectResponse(url="/#/loom", status_code=307)

    # The favicon is a FILE, not an inline data: URI, and that is the fix for a
    # real bug rather than a preference. The icon used to be a
    # `data:image/svg+xml,...` href; some client reached this server on every
    # page load asking for `/>data:image/svg+xml,...` -- the href verbatim with
    # a `>` glued on front, resolved against `<base href="/">` because `>data`
    # is not a scheme. Our markup was well-formed, so the mis-parse was theirs.
    # Measured 2026-09-06: the logged path was byte-for-byte `"/>" + href`.
    # A plain relative path does NOT stop it: on 2026-10-06 a client on the
    # owner's phone asked for `/>apple-touch-icon.png` the same way. What the
    # file buys is that the stray request is one short 404, where it used to
    # be a whole data: URI in the log on every page load. Nothing is mounted
    # for the mis-parsed path: the real icon is served, and this tree mounts
    # only its real shape.
    # /favicon.ico serves the same SVG: a browser asks for it by convention
    # on any response that names no icon (a JSON error page, a 403).
    @app.api_route("/icon.svg", methods=["GET", "HEAD"], include_in_schema=False)
    @app.api_route("/favicon.ico", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_icon(request: Request):
        return _serve(FRONTEND_DIR / "icon.svg", request)

    # Home Screen app files (plan_dark_mode.md Phase 3). iOS asks for the icon
    # at this path by convention; the manifest is linked from index.html.
    @app.api_route("/manifest.json", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_manifest(request: Request):
        return _serve(FRONTEND_DIR / "manifest.json", request)

    @app.api_route("/apple-touch-icon.png", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_touch_icon(request: Request):
        return _serve(FRONTEND_DIR / "apple-touch-icon.png", request)

    @app.api_route(
        "/v1/ui/applets",
        methods=["GET"],
        summary="List UI Applets",
        description="Discover validated frontend applet manifests served under /applets/.",
        tags=["Frontend"],
    )
    def serve_frontend_applets():
        return JSONResponse(
            {"applets": discover_applets(FRONTEND_DIR)},
            headers=_NO_CACHE,
        )

    @app.api_route("/core/{rest:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_core(request: Request, rest: str):
        return _serve(FRONTEND_DIR / "core" / rest, request)

    @app.api_route("/applets/{rest:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_applet_asset(request: Request, rest: str):
        return _serve(FRONTEND_DIR / "applets" / rest, request)

    @app.api_route("/js/{rest:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_js(request: Request, rest: str):
        return _serve(FRONTEND_DIR / "js" / rest, request)

    @app.api_route("/css/{rest:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_frontend_css(request: Request, rest: str):
        return _serve(FRONTEND_DIR / "css" / rest, request)
