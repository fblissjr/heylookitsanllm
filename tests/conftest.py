# tests/conftest.py
#
# Root conftest providing shared fixtures for all test modules.

import os
import sys
import tempfile
from unittest.mock import patch

import pytest

# Isolate telemetry writes to a temp dir so tests never pollute the repo's logs/.
# Both the observability spine (observability_log_dir()) and memory.py's
# DEFAULT_LOG_DIR honor HEYLOOK_LOGS_DIR; memory.py reads it at import time, so
# this must run before any heylook module import -- module top is early enough.
# setdefault: respect an explicit HEYLOOK_LOGS_DIR from the environment.
os.environ.setdefault("HEYLOOK_LOGS_DIR", tempfile.mkdtemp(prefix="heylook-test-logs-"))

# Isolate the access gate and admin token so unit/contract tests never inherit
# a shell HEYLOOK_API_KEY or the operator's real ~/.heylook/api_key on disk.
# Tests that exercise authentication set these explicitly via monkeypatch.
os.environ.pop("HEYLOOK_API_KEY", None)
os.environ["HEYLOOK_API_KEY_FILE"] = ""
os.environ.pop("HEYLOOK_ADMIN_TOKEN", None)

# Activate the canonical local MLX/Python overlays built by scripts/build_mlx.py
# before any test imports mlx (no-op when absent or HEYLOOK_OVERLAYS=0; does not
# import mlx itself, so zero-MLX tests stay zero-MLX).
from heylook_llm.mlx_overlay import activate_all_overlays

activate_all_overlays(log=False)

from heylook_llm.config import (
    ChatMessage,
    ChatRequest,
    ImageContentPart,
    ImageUrl,
    TextContentPart,
)

from helpers.mlx_mock import create_mlx_module_mocks


# ---------------------------------------------------------------------------
# Marker registration (supplements pyproject.toml markers)
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line("markers", "unit: Unit tests")
    config.addinivalue_line("markers", "integration: Integration tests")


@pytest.fixture(autouse=True)
def _reset_observability():
    """Deterministic observability global state per test.

    The spine's level/log-dir are module globals mutated by ``configure()``; a
    test leaving level='off' would otherwise silence another test's expected
    telemetry (and the memory.py master off-gate depends on the level). Reset to
    a clean baseline before each test; tests that need a specific level set it
    themselves in-body (autouse runs first, so their override wins).
    """
    from heylook_llm import observability
    from heylook_llm.auth import get_login_rate_limiter, get_session_store
    observability.configure(level="minimal", log_dir=os.environ["HEYLOOK_LOGS_DIR"])
    get_session_store().clear()
    get_login_rate_limiter().clear()
    yield
    get_session_store().clear()
    get_login_rate_limiter().clear()


# ---------------------------------------------------------------------------
# MLX mocking fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_mlx():
    """Patch sys.modules so MLX provider code can be imported on any platform."""
    modules = create_mlx_module_mocks()
    with patch.dict(sys.modules, modules):
        # The generation gate is a process-global singleton (shared across all
        # providers -- one GPU). Reset it per test so each test's provider
        # creates a fresh gate with its own max_queue_depth config.
        # The singleton lives in generation_gate since v1.79.60 (the gguf
        # provider shares it); resetting the old mlx_provider attribute did
        # nothing after the move, which is the kind of dead reset that keeps a
        # suite green while isolating nothing.
        from heylook_llm.providers.common.generation_gate import reset_process_gate
        reset_process_gate()
        yield modules


@pytest.fixture
def mock_mlx_provider(mock_mlx):
    """Return an MLXProvider instance with all MLX deps mocked.

    The provider is constructed but load_model() is NOT called -- tests should
    call it explicitly or set up model/processor manually.
    """
    # Import inside fixture so the sys.modules patch is active
    from heylook_llm.providers.mlx_provider import MLXProvider

    provider = MLXProvider(
        model_id="test-model",
        config={"model_path": "/fake/model", "modalities": ["text"]},
        verbose=False,
    )
    return provider


@pytest.fixture
def mock_vlm_provider(mock_mlx):
    """Return an MLXProvider configured as a VLM (vision=True)."""
    from heylook_llm.providers.mlx_provider import MLXProvider

    provider = MLXProvider(
        model_id="test-vlm",
        config={"model_path": "/fake/vlm", "modalities": ["text", "vision"]},
        verbose=False,
    )
    return provider


# ---------------------------------------------------------------------------
# Request / message fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_multimodal_request() -> ChatRequest:
    """ChatRequest with image content."""
    return ChatRequest(
        model="test-vlm",
        messages=[
            ChatMessage(
                role="user",
                content=[
                    TextContentPart(type="text", text="What is in this image?"),
                    ImageContentPart(
                        type="image_url",
                        image_url=ImageUrl(url="data:image/png;base64,iVBOR..."),
                    ),
                ],
            ),
        ],
        max_tokens=256,
    )
