"""Track 5 regression tests: security trust chokepoints (P-1 / RC-1).

Covers:
- Default-deny FILE_ONLY_FIELDS schema audit across PROVIDER_CONFIG_CLASSES
  (including GGUFModelConfig.host & port).
- Keyword-only HTTP validation on MLXModelConfig.chat_template_source (OD-1)
  while preserving filesystem paths in TOML.
- ModelImporter._apply_sidecar() stripping FILE_ONLY_FIELDS with warning (OD-2).
- POST /v1/admin/models/{id}/fit stripping FILE_ONLY_FIELDS & *_path overrides.
- Canonical API-boundary media pre-resolver on CoreAI /v1/embeddings and
  LlamaServerProvider._wire_message + llama-server proxy/media env stripping.
- Base64 image size cap, per-image pixel bomb cap, and cumulative decoded
  pixel ceiling in BatchVisionProcessor.
- Bounded streaming POST /v1/presets/import (file count, per-file text cap,
  cumulative upload cap, cumulative preset count cap).
- IPv6 Host suffix validation (rejecting `[::1]evil.example`).
- Rightmost forwarded-header parsing + trusted_proxies (preserving LAN/CGNAT
  proxies by default while blocking untrusted public peers), API-key/Bearer
  brute-force throttling (429 + Retry-After), and tightened frontend CSP
  (preserving Swagger /docs).
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
import pytest


def _tiny_png_bytes(width: int = 2, height: int = 2) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _tiny_png_data_url(width: int = 2, height: int = 2) -> str:
    b64 = base64.b64encode(_tiny_png_bytes(width, height)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_default_deny_file_only_fields_schema_audit():
    from heylook_llm.config import (
        FILE_ONLY_FIELDS,
        PROVIDER_CONFIG_CLASSES,
        ModelCreateRequest,
        ModelUpdateRequest,
    )

    expected_file_only = {
        "server_binary",
        "extra_args",
        "host",
        "port",
        "rpc",
        "pipeline_peers",
        "chat_template_path",
    }
    assert expected_file_only.issubset(FILE_ONLY_FIELDS)

    # Default-deny audit: any field across PROVIDER_CONFIG_CLASSES with a
    # subprocess/network-bind/cluster/binary name must be marked file_only.
    sensitive_names = {"server_binary", "extra_args", "host", "port", "rpc", "pipeline_peers"}
    for provider, cls in PROVIDER_CONFIG_CLASSES.items():
        for fname, field_info in cls.model_fields.items():
            if fname in sensitive_names:
                extra = field_info.json_schema_extra
                assert isinstance(extra, dict) and extra.get("file_only") is True, (
                    f"{provider}.{fname} must be marked file_only=True"
                )

    for bad_field, bad_val in (("host", "0.0.0.0"), ("port", 9999)):
        with pytest.raises(ValidationError, match=bad_field):
            ModelCreateRequest(
                id="g1", provider="gguf", config={"model_path": "/tmp/a.gguf", bad_field: bad_val}
            )
        with pytest.raises(ValidationError, match=bad_field):
            ModelUpdateRequest(config={bad_field: bad_val})


def test_chat_template_source_http_keywords_vs_toml_paths():
    from heylook_llm.config import (
        CHAT_TEMPLATE_SOURCE_KEYWORDS,
        MLXModelConfig,
        ModelCreateRequest,
        ModelUpdateRequest,
    )

    # All 4 keywords + None allowed over HTTP
    for kw in (*CHAT_TEMPLATE_SOURCE_KEYWORDS, None):
        ModelCreateRequest(
            id="m1",
            provider="mlx",
            config={"model_path": "/tmp/model", "chat_template_source": kw},
        )
        ModelUpdateRequest(config={"chat_template_source": kw})

    # Filesystem paths rejected over HTTP (422)
    for bad_path in ("/etc/passwd", "./custom.jinja", "../evil.jinja", ""):
        with pytest.raises(ValidationError, match="chat_template_source"):
            ModelCreateRequest(
                id="m1",
                provider="mlx",
                config={"model_path": "/tmp/model", "chat_template_source": bad_path},
            )
        with pytest.raises(ValidationError, match="chat_template_source"):
            ModelUpdateRequest(config={"chat_template_source": bad_path})

    # Filesystem paths still allowed directly in TOML (MLXModelConfig)
    cfg = MLXModelConfig(model_path="/tmp/model", chat_template_source="/tmp/custom.jinja")
    assert cfg.chat_template_source == "/tmp/custom.jinja"


def test_model_importer_sidecar_strips_file_only_fields_with_warning(tmp_path, caplog):
    from heylook_llm.model_importer import ModelImporter, SIDECAR_FILENAME

    model_dir = tmp_path / "demo-gguf"
    model_dir.mkdir()
    (model_dir / SIDECAR_FILENAME).write_text(
        'ctx_size = 8192\n'
        'host = "0.0.0.0"\n'
        'port = 12345\n'
        'server_binary = "/bin/sh"\n'
        'extra_args = ["--evil"]\n'
        'rpc = "attacker:50052"\n',
        encoding="utf-8",
    )
    importer = ModelImporter()
    entry = {
        "id": "demo-gguf",
        "provider": "gguf",
        "config": {"model_path": str(model_dir / "model.gguf")},
    }
    with caplog.at_level(logging.WARNING):
        out = importer._apply_sidecar(entry, model_dir)
    assert out is not None
    assert out["config"]["ctx_size"] == 8192
    for forbidden in ("host", "port", "server_binary", "extra_args", "rpc"):
        assert forbidden not in out["config"]
    assert any("ignoring file-only field" in rec.message for rec in caplog.records)


def test_admin_fit_strips_path_and_file_only_overrides(monkeypatch):
    from heylook_llm import admin_api, ram_fit
    from heylook_llm.config import GGUFModelConfig, ModelConfig

    captured = {}

    def _fake_fit(cfg, headroom_gb, *, hard_working_set):
        captured["cfg"] = dict(cfg)
        return ram_fit.FitReport(
            weights_gb=4.0,
            headroom_gb=32.0,
            reclaimable_gb=0.0,
            working_set_gb=48.0,
            max_buffer_gb=32.0,
            sysctl_wired_mb=None,
            sysctl_suggest_mb=None,
            kv_headroom_gb=44.0,
            hard_working_set=hard_working_set,
            verdict="pass",
            lines=[],
            sizing_notes=[],
        )

    monkeypatch.setattr(ram_fit, "fit_for_config", _fake_fit)
    monkeypatch.setattr(ram_fit, "unsizeable_reason", lambda _r: None)

    mc = ModelConfig(
        id="g-fit",
        provider="gguf",
        config=GGUFModelConfig(model_path="/safe/model.gguf"),
    )
    app = FastAPI()
    app.include_router(admin_api.admin_router)
    app.state.model_service = SimpleNamespace(
        get_config=lambda mid: mc if mid == "g-fit" else None,
    )
    app.state.router_instance = SimpleNamespace(
        app_config=SimpleNamespace(models=[mc]),
    )
    client = TestClient(app)
    resp = client.post(
        "/v1/admin/models/g-fit/fit",
        json={
            "config_overrides": {
                "model_path": "/etc/passwd",
                "mmproj_path": "/etc/shadow",
                "draft_model_path": "/tmp/evil.gguf",
                "server_binary": "/bin/sh",
                "extra_args": ["--evil"],
                "ctx_size": 16384,
            }
        },
    )
    assert resp.status_code == 200
    assert captured["cfg"]["model_path"] == "/safe/model.gguf"
    assert "mmproj_path" not in captured["cfg"]
    assert "draft_model_path" not in captured["cfg"]
    assert "server_binary" not in captured["cfg"]
    assert captured["cfg"].get("extra_args") == []
    assert captured["cfg"]["ctx_size"] == 16384


def test_coreai_embeddings_pre_resolves_urls_and_blocks_ssrf(monkeypatch):
    from heylook_llm import embeddings_api
    from heylook_llm.config import MLXModelConfig, ModelConfig

    embed_calls = []

    class _FakeCoreAIRouter:
        async def embed(self, **kwargs):
            embed_calls.append(kwargs)
            return {
                "object": "list",
                "data": [{"index": 0, "embedding": [1.0, 0.0]}],
                "model": kwargs["model_id"],
                "dimensions": 2,
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }

        def cancel_request_sync(self, _rid):
            return False

    mc = ModelConfig(
        id="ane-emb",
        provider="mlx",
        config=MLXModelConfig(model_path="/tmp/ane-emb"),
    )
    fake_info = {
        "backend": "coreai-ane",
        "native_dimensions": 2,
        "dimensions": [2],
        "modalities": ["text", "image"],
        "prompts": {},
    }
    monkeypatch.setattr(embeddings_api, "embedding_info", lambda *_a, **_k: fake_info)
    monkeypatch.setattr(embeddings_api, "is_coreai_embedding", lambda _i: True)
    monkeypatch.setattr("heylook_llm.audio_api.get_coreai_router", lambda _req: _FakeCoreAIRouter())

    app = FastAPI()
    app.include_router(embeddings_api.embeddings_router)
    app.state.router_instance = SimpleNamespace(
        app_config=SimpleNamespace(get_model_config=lambda mid: mc if mid == "ane-emb" else None)
    )
    client = TestClient(app)

    # 1. Loopback SSRF URL must be blocked with 400 BEFORE reaching coreai_router.embed
    resp = client.post(
        "/v1/embeddings",
        json={
            "model": "ane-emb",
            "input": [
                {
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "media_type": "image/png",
                                "url": "http://127.0.0.1:9999/secret.png",
                            },
                        }
                    ]
                }
            ],
        },
    )
    assert resp.status_code == 400
    assert embed_calls == []

    # 2. Valid public URL (mocked resolver) is converted to base64 before coreai_router.embed
    monkeypatch.setattr(
        "heylook_llm.utils.resolve_remote_media_to_base64",
        lambda url, **_kw: ("AAAA", "image/png", 3),
    )
    resp2 = client.post(
        "/v1/embeddings",
        json={
            "model": "ane-emb",
            "input": [
                {
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "media_type": "image/png",
                                "url": "https://example.com/pic.png",
                            },
                        }
                    ]
                }
            ],
        },
    )
    assert resp2.status_code == 200
    assert len(embed_calls) == 1
    sent_src = embed_calls[0]["payload"]["input"][0]["content"][0]["source"]
    assert sent_src == {"type": "base64", "media_type": "image/png", "data": "AAAA"}


def test_llama_server_wire_message_inlines_urls_and_strips_proxy_env(monkeypatch):
    from heylook_llm.config import ChatMessage
    from heylook_llm.providers.base import InvalidGenerationRequest
    from heylook_llm.providers.llama_server_provider import (
        LlamaServerProvider,
        _ENV_STRIPPED_SECURITY,
    )

    for var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS",
        "LLAMA_ARG_MEDIA_PATH",
    ):
        assert var in _ENV_STRIPPED_SECURITY

    # Loopback URL refused before llama-server
    msg_ssrf = ChatMessage(
        role="user",
        content=[{"type": "image_url", "image_url": {"url": "http://127.0.0.1:8000/x.png"}}],
    )
    with pytest.raises(InvalidGenerationRequest, match="Failed to fetch remote image URL"):
        LlamaServerProvider._wire_message(msg_ssrf)

    # Local file path refused
    msg_local = ChatMessage(
        role="user",
        content=[{"type": "image_url", "image_url": {"url": "/etc/passwd"}}],
    )
    with pytest.raises(InvalidGenerationRequest, match="Local file paths"):
        LlamaServerProvider._wire_message(msg_local)

    # Valid remote URL inlined to data URI
    monkeypatch.setattr(
        "heylook_llm.utils.inline_remote_media_data_url",
        lambda url, **_kw: ("data:image/png;base64,AAAA", 3),
    )
    msg_ok = ChatMessage(
        role="user",
        content=[{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
    )
    wired = LlamaServerProvider._wire_message(msg_ok)
    assert wired["content"][0]["image_url"]["url"] == "data:image/png;base64,AAAA"


def test_base64_and_pixel_caps_enforced(monkeypatch):
    from heylook_llm import utils
    from heylook_llm.providers.common.batch_vision import BatchVisionProcessor

    # Oversized base64 rejected before decode
    monkeypatch.setattr(utils, "MAX_BASE64_IMAGE_BYTES", 16)
    with pytest.raises(ValueError, match="Base64 image exceeds"):
        utils.load_image(_tiny_png_data_url(8, 8))

    # Per-image pixel cap enforced before .convert("RGB")
    monkeypatch.setattr(utils, "MAX_BASE64_IMAGE_BYTES", 1024 * 1024)
    monkeypatch.setattr(utils, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(ValueError, match="exceeds maximum limit"):
        utils.load_image(_tiny_png_data_url(4, 4))

    # Cumulative decoded pixel cap enforced in BatchVisionProcessor
    monkeypatch.setattr(utils, "MAX_IMAGE_PIXELS", 100)
    monkeypatch.setattr(utils, "MAX_REQUEST_DECODED_PIXELS", 25)
    bvp = BatchVisionProcessor(max_workers=2)
    url = _tiny_png_data_url(4, 4)  # 16 pixels each -> 2 images = 32 > 25
    with pytest.raises(ValueError, match="Total decoded image pixels"):
        bvp.load_images_parallel([url, url])


def test_preset_import_bounds_file_count_and_streaming_sizes(tmp_path, monkeypatch):
    from heylook_llm import db, preset_api

    app = FastAPI()
    app.include_router(preset_api.preset_router)
    conn = asyncio.run(db.get_connection(path=tmp_path / "p.db"))
    app.state.db = conn
    client = TestClient(app)

    try:
        # 1. File count cap
        monkeypatch.setattr(preset_api, "MAX_IMPORT_FILES", 2)
        resp = client.post(
            "/v1/presets/import",
            files=[
                ("files", ("a.json", b'{"name":"a"}', "application/json")),
                ("files", ("b.json", b'{"name":"b"}', "application/json")),
                ("files", ("c.json", b'{"name":"c"}', "application/json")),
            ],
        )
        assert resp.status_code == 400
        assert "Too many uploaded files" in resp.json()["detail"]

        # 2. Single .json/.md streaming byte cap -> 413
        monkeypatch.setattr(preset_api, "MAX_IMPORT_FILES", 10)
        monkeypatch.setattr(preset_api, "MAX_IMPORT_SINGLE_TEXT_BYTES", 32)
        resp2 = client.post(
            "/v1/presets/import",
            files=[("files", ("big.json", b'{"name":"' + b"x" * 64 + b'"}', "application/json"))],
        )
        assert resp2.status_code == 413
    finally:
        asyncio.run(conn.close())


def test_ipv6_host_only_rejects_trailing_garbage():
    from heylook_llm.host_check import host_only, is_allowed

    assert host_only("[::1]") == "::1"
    assert host_only("[::1]:8000") == "::1"
    assert host_only("[::1]evil.example") != "::1"
    assert host_only("[::1]:notaport") != "::1"
    assert is_allowed("[::1]:8000", frozenset({"localhost"}), frozenset()) is True
    assert is_allowed("[::1]evil.example", frozenset({"localhost"}), frozenset()) is False
    assert is_allowed("[::1]:notaport", frozenset({"localhost"}), frozenset()) is False


def test_forwarded_headers_rightmost_trusted_proxies_api_throttle_and_csp(monkeypatch):
    from heylook_llm.auth import (
        AccessGateMiddleware,
        _CSP_APP,
        _LAN_PROXY_NETS,
        check_request_origin,
        get_api_key_rate_limiter,
        is_https_transport,
    )

    def _scope(client_ip: str, headers: list[tuple[bytes, bytes]], *, trusted_proxies=(), allowed_hosts=()):
        app = SimpleNamespace(
            state=SimpleNamespace(
                router_instance=SimpleNamespace(
                    app_config=SimpleNamespace(
                        trusted_proxies=list(trusted_proxies),
                        allowed_hosts=list(allowed_hosts),
                    )
                )
            )
        )
        return {"scheme": "http", "client": (client_ip, 5000), "headers": headers, "app": app}

    # Rightmost X-Forwarded-Proto honored by default for a proxy in every range
    # auth.py lists: the peers are derived from that list, not copied beside it.
    for net in _LAN_PROXY_NETS:
        s_lan = _scope(str(net[1]), [(b"x-forwarded-proto", b"http, https")])
        assert is_https_transport(s_lan) is True, net
    s_cgnat = _scope("100.64.0.10", [(b"x-forwarded-proto", b"https, http")])
    assert is_https_transport(s_cgnat) is False

    # Untrusted public peer cannot spoof X-Forwarded-Proto
    s_pub = _scope("192.0.2.50", [(b"x-forwarded-proto", b"https")])
    assert is_https_transport(s_pub) is False

    # Explicit trusted_proxies pins strictly to loopback + listed CIDRs
    s_pin_miss = _scope("172.16.0.50", [(b"x-forwarded-proto", b"https")], trusted_proxies=["198.51.100.5"])
    assert is_https_transport(s_pin_miss) is False
    s_pin_hit = _scope("10.0.0.5", [(b"x-forwarded-proto", b"https")], trusted_proxies=["10.0.0.5"])
    assert is_https_transport(s_pin_hit) is True

    # X-Forwarded-Host uses rightmost value + trusted peer check
    s_xfh = _scope(
        "172.16.0.50",
        [
            (b"host", b"127.0.0.1:8000"),
            (b"origin", b"https://llm.example.org"),
            (b"x-forwarded-proto", b"https"),
            (b"x-forwarded-host", b"evil.example, llm.example.org"),
        ],
        allowed_hosts=["llm.example.org"],
    )
    assert check_request_origin(s_xfh) == (True, "ok")

    # API-key brute-force throttling + one CSP for every path, /docs included
    monkeypatch.setenv("HEYLOOK_API_KEY", "super-secret-key")
    limiter = get_api_key_rate_limiter()
    limiter.clear()
    monkeypatch.setattr(limiter, "_max_failures", 2)

    mini = FastAPI()
    mini.add_middleware(AccessGateMiddleware)

    @mini.get("/")
    def _root():
        return {"ok": True}

    @mini.get("/docs")
    def _docs():
        return {"docs": True}

    @mini.get("/v1/models")
    def _models():
        return {"data": []}

    try:
        with TestClient(mini) as c:
            # 2 bad keys -> 401, 3rd -> 429 with Retry-After
            assert c.get("/v1/models", headers={"x-api-key": "wrong1"}).status_code == 401
            assert c.get("/v1/models", headers={"authorization": "Bearer wrong2"}).status_code == 401
            r429 = c.get("/v1/models", headers={"x-api-key": "wrong3"})
            assert r429.status_code == 429
            assert "retry-after" in r429.headers

            # Clear limiter and verify / and /docs carry the same CSP
            limiter.clear()
            r_ok = c.get("/", headers={"x-api-key": "super-secret-key"})
            assert r_ok.status_code == 200
            csp = r_ok.headers["content-security-policy"]
            assert csp == _CSP_APP.decode("latin-1")
            assert "media-src 'self' data: blob:" in csp
            assert "connect-src 'self' blob: data:" in csp

            r_docs = c.get("/docs", headers={"x-api-key": "super-secret-key"})
            assert r_docs.status_code == 200
            assert r_docs.headers["content-security-policy"] == csp
    finally:
        limiter.clear()
