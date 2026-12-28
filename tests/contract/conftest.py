# tests/contract/conftest.py
#
# Shared fixtures for contract tests. Creates a FastAPI TestClient backed by
# mock router and service objects -- no real models, no MLX hardware needed.

import os
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

# Isolate the App DB before ANYTHING imports heylook_llm.db or builds the app.
#
# Without this the suite falls through to db.py's default, `data/conversations
# .duckdb` -- the REAL store, repo-relative. A running dev server holds that
# file lock, so the whole suite errors out with
# `IOException: Could not set lock on data/conversations.duckdb` (87 of them,
# observed 2026-08-31). AGENTS.md says any failure is a regression and there
# is no pre-existing-failure allowlist, so that reads as 87 regressions of
# whatever branch you happen to be on -- the suite's green was silently
# conditional on no server running.
#
# Set at IMPORT time, not in a fixture: the `app` fixture is session-scoped
# and opens the connection during lifespan, so a fixture would have to win an
# ordering race that nothing enforces. `tests/e2e` already isolates the same
# way; this brings the contract suite in line with it.
#
# Contract tests must never touch real conversations regardless -- the lock is
# what made the omission visible, not what makes it wrong.
_DB_DIR = tempfile.mkdtemp(prefix="heylook-contract-db-")
os.environ["HEYLOOK_DATA_DIR"] = _DB_DIR
os.environ["HEYLOOK_DB_PATH"] = str(Path(_DB_DIR) / "contract.db")
os.environ["HEYLOOK_LOGS_DIR"] = str(Path(_DB_DIR) / "logs")

from helpers.mlx_mock import FakeChunk, create_mlx_module_mocks, real_mlx_available
from heylook_llm.config import AppConfig
from heylook_llm.providers.base import BaseProvider


# ---------------------------------------------------------------------------
# Test model configs
# ---------------------------------------------------------------------------

TEST_MODELS_DATA = {
    "models": [
        {
            "id": "test-mlx-model",
            "provider": "mlx",
            "description": "Test MLX model for contract tests",
            "tags": ["test"],
            "enabled": True,
            "config": {"model_path": "/fake/mlx-model", "modalities": ["text"]},
        },
        {
            # A gguf row, so routes with a provider branch (context fields on
            # the admin row, load settings on /reload) have both arms reachable.
            # FakeProvider serves it like any other id; its path does not
            # exist, which is the "header unreadable" case on purpose.
            "id": "test-gguf-model",
            "provider": "gguf",
            "description": "Test gguf model for contract tests",
            "tags": ["test"],
            "enabled": True,
            "config": {"model_path": "/fake/model.gguf"},
        },
    ],
    "max_loaded_models": 2,
    # TestClient's Host; the DNS-rebinding guard refuses a name it is not told
    # about, exactly as it would on a real deployment.
    "allowed_hosts": ["testserver"],
}

# Derived so a roster change updates every count and id assertion at once. The
# hardcoded `== 2` these replace broke in three places the moment a third row
# was added, which is the hand-copied constant list this repo derives away.
TEST_MODEL_IDS = frozenset(m["id"] for m in TEST_MODELS_DATA["models"])


# ---------------------------------------------------------------------------
# Fake provider that yields canned chunks
# ---------------------------------------------------------------------------

class FakeProvider(BaseProvider):
    """Minimal provider that yields pre-set FakeChunks.

    SUBCLASSES BaseProvider rather than duck-typing it. It used to hand-roll
    the surface (provider_name / check_capacity / template_info), which meant
    every new obligation on the provider contract had to be remembered here
    too -- and the first one that wasn't (``effective_thinking``, 2026-08-07)
    turned every route test into a 500 with no hint of why. Inheriting means
    a contract addition arrives with its default already in place, and only a
    DELIBERATE difference needs to be written down.
    """

    provider_name = "mlx"  # telemetry's provider type

    def __init__(self, model_id: str, config: dict | None = None):
        # Real config shape, so cascade-derived answers (effective_thinking)
        # match what a real MLX provider would say for the same request.
        super().__init__(model_id, config or {"model_path": "/fake/mlx-model", "modalities": ["text"]}, False)
        self.processor = None

    def load_model(self):
        """Nothing to load; the fixtures hand out ready providers."""

    def template_info(self):
        """None -> pass-through reasoning parser. Stated explicitly because
        it is a CHOICE (these tests assert unparsed passthrough), not just
        the inherited default."""
        return None

    def create_chat_completion(self, request, abort_event=None):
        """Yield FakeChunks. A real generator (not a list_iterator) so the
        route's generator.close() -- which releases the generation gate -- works.
        ``abort_event`` matches the provider contract (per-request cancel signal).
        """
        # A real GenerationChunk carries peak_memory on EVERY chunk (the MLX
        # engine reports mx.get_peak_memory() each time), not only the last --
        # so every chunk carries one here, rising, which also exercises
        # ChunkTelemetry's max() latch rather than just its last write.
        yield FakeChunk("Hello", token_id=1, peak_memory=0.5, prompt_tps=42.5)
        yield FakeChunk(", ", token_id=2, peak_memory=1.25)
        yield FakeChunk("world!", token_id=3, peak_memory=0.9)


class FakeGGUFProvider(FakeProvider):
    """Minimal GGUF stand-in exercising LlamaServerProvider's observed contract."""

    provider_name = "gguf"

    def __init__(self, model_id: str, config: dict | None = None):
        super().__init__(model_id, config or {"model_path": "/fake/model.gguf"})
        self.running_ctx = 4096
        self.loaded_chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        self.chat_template_caps = {"supports_tools": False}

    def describe_observed(self):
        from heylook_llm.providers.contract import Fact, Observed
        from heylook_llm.providers.gguf_describe import flash_attn_setting

        return Observed(
            context_running=Fact(
                value=self.running_ctx,
                provenance="observed",
                source="FakeGGUFProvider /props at ready",
            ),
            loaded_template=self.loaded_chat_template,
            template_caps=dict(self.chat_template_caps),
            settings={
                "flash_attn": flash_attn_setting(self.config, "on", loaded=True),
            },
            speculative={
                "in_force": Fact(
                    value=False,
                    provenance="observed",
                    source="spawned without a drafter",
                ),
            },
            cache={
                "ram_budget_mib": Fact(
                    value=8192,
                    provenance="observed",
                    source="-cram 8192 (FakeGGUFProvider)",
                ),
            },
            decoding={
                "mode": Fact(
                    value="autoregressive",
                    provenance="observed",
                    source="llama-server autoregressive decode",
                ),
                "request_fields": Fact(
                    value=None,
                    provenance="observed",
                    source="every sampler field reaches llama-server",
                ),
                "continue_final_message": Fact(
                    value="trailing_assistant_only",
                    provenance="observed",
                    source="llama-server continues only a trailing assistant turn",
                ),
            },
        )


# ---------------------------------------------------------------------------
# Mock ModelRouter
# ---------------------------------------------------------------------------

class MockRouter:
    """Mimics the ModelRouter interface for contract tests."""

    def __init__(self):
        self.app_config = AppConfig(**TEST_MODELS_DATA)
        self.providers = OrderedDict()
        self.config_path = "models.toml"
        self.log_level = 40  # ERROR -- suppress logging noise in tests
        self.max_loaded_models = 2

    def list_available_models(self):
        return [m.id for m in self.app_config.models]

    def get_provider(self, model_id):
        # Imported lazily: router pulls in the MLX stack, which is only mocked
        # once the fixtures have run.
        from heylook_llm.router import ModelNotFound

        model_config = self.app_config.get_model_config(model_id)
        if not model_config:
            # ModelNotFound, matching the real router: id-resolution failure is
            # the client's fault (400), while a bare ValueError from here means
            # the LOAD failed and must stay a 500.
            raise ModelNotFound(f"Model '{model_id}' not found or not enabled")
        if model_id not in self.providers:
            if model_config.provider == "gguf":
                cfg_dict = (
                    model_config.config.model_dump()
                    if hasattr(model_config.config, "model_dump")
                    else dict(model_config.config or {})
                )
                self.providers[model_id] = FakeGGUFProvider(model_id, cfg_dict)
            else:
                self.providers[model_id] = FakeProvider(model_id)
        return self.providers[model_id]

    def get_loaded_models(self):
        return dict(self.providers)

    def get_model_status(self, model_id):
        loaded = model_id in self.providers
        return {
            "loaded": loaded,
            "memory_mb": 100.0 if loaded else None,
            "context_used": 0 if loaded else None,
            "context_capacity": 4096 if loaded else None,
            "requests_active": 0 if loaded else None,
        }

    # The lifespan warms the real router's row facts in a background thread;
    # a stand-in has no caches worth warming.
    warm_model_facts_on_load = False

    def prewarm_startup_model(self):
        """The lifespan's `--model-id` pre-warm; the mock has none to load."""

    def warm_model_facts(self):
        pass

    def reload_config(self):
        pass

    def is_loading(self, model_id):
        return False

    def clear_cache(self):
        pass

    def unload_model(self, model_id):
        return self.providers.pop(model_id, None) is not None

    def unload_all(self):
        ids = list(self.providers)
        self.providers.clear()
        return ids

    def stale_reload_fields(self, model_id):
        # Real ModelRouter has this (router.py:564) and the admin list route
        # calls it for every LOADED row. The fake lacked it, so any test that
        # loaded a model before listing got a 500 -- unreachable while the
        # load tests lived inside test_admin.py and ran after the list tests,
        # and newly reachable once they moved to their own file. A fake that
        # only answers the calls made in one file ordering is not a fake.
        return []


# ---------------------------------------------------------------------------
# Mock ModelService
# ---------------------------------------------------------------------------

class MockModelService:
    """Mimics ModelService for admin endpoint tests."""

    def __init__(self):
        self.app_config = AppConfig(**TEST_MODELS_DATA)
        self.config_path = Path("heylook.toml")

    def list_configs(self):
        return list(self.app_config.models)

    def get_config(self, model_id):
        return self.app_config.get_model_config(model_id)

    def has_explicit_config(self, model_id):
        return self.get_config(model_id) is not None


    def update_config(self, model_id, updates):
        """Apply a config update to the in-memory roster (what the real
        service writes to models.toml)."""
        from heylook_llm.config import ModelConfig
        for i, mc in enumerate(self.app_config.models):
            if mc.id != model_id:
                continue
            data = mc.model_dump(exclude_unset=True)
            cfg = dict(data.get("config") or {})
            changed = []
            for key, value in (updates.get("config") or {}).items():
                if value is None:
                    if cfg.pop(key, None) is not None:
                        changed.append(key)
                elif cfg.get(key) != value:
                    cfg[key] = value
                    changed.append(key)
            data["config"] = cfg
            self.app_config.models[i] = ModelConfig(**data)
            return self.app_config.models[i], changed
        raise ValueError(f"Model '{model_id}' not found")


# ---------------------------------------------------------------------------
# App + TestClient fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def mlx_mocks():
    """Patch sys.modules so MLX imports don't fail on non-Apple hardware.

    CONDITIONAL, and that is the whole point (2026-08-18): contract tests never
    run a real generation path -- they drive FakeProvider -- so the mock exists
    ONLY so ``import heylook_llm.api`` (which pulls the whole provider stack,
    every module of which imports mlx at module level) succeeds where MLX is
    absent. Where MLX is really installed, patching is pure damage and made
    INVOCATION ORDER LOAD-BEARING two ways:

    - This fixture is session-scoped, so the patch stands until the whole run
      ends. ``pytest tests/contract/ tests/unit/`` therefore ran every unit
      test under MagicMock ``mlx`` -- ~57 failures + 8 collection errors that
      all passed in isolation.
    - Worse than scope: a heylook module FIRST imported while the patch is
      active binds MagicMocks into its own namespace PERMANENTLY (the module
      object outlives the patch), so narrowing the scope alone would not have
      fixed it.

    Skipping the patch outright on Apple hardware removes both. It also fixes
    isolated contract runs, which the mock tree was actively breaking: it
    shadowed the real ``mlx_lm`` with a MagicMock that has no
    ``tokenizer_utils`` submodule.
    """
    if real_mlx_available():
        yield None
        return
    modules = create_mlx_module_mocks()
    with patch.dict(sys.modules, modules):
        yield modules


_SESSION_ROUTER: MockRouter | None = None


@pytest.fixture(autouse=True)
def _reset_mock_router_providers():
    """Keep MockRouter.providers isolated between tests without eagerly booting `app`."""
    if _SESSION_ROUTER is not None:
        _SESSION_ROUTER.providers.clear()
    yield
    if _SESSION_ROUTER is not None:
        _SESSION_ROUTER.providers.clear()


@pytest.fixture(scope="session")
def app(mlx_mocks):
    """Create and configure the FastAPI app with mock router and service."""
    global _SESSION_ROUTER
    from heylook_llm.api import app as fastapi_app

    mock_router = MockRouter()
    mock_service = MockModelService()
    _SESSION_ROUTER = mock_router

    fastapi_app.state.router_instance = mock_router
    fastapi_app.state.model_service = mock_service

    return fastapi_app


@pytest.fixture(scope="session")
def client(app):
    """TestClient for making in-process HTTP requests."""
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def mock_router(app):
    """Access the mock router from app state (for per-test assertions)."""
    return app.state.router_instance


@pytest.fixture
def mock_service(app):
    """Access the mock service from app state (for per-test assertions)."""
    return app.state.model_service
