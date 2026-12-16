"""Track 3b regression tests: subprocess_lifecycle zombie reaping, GGUF mid-prefill socket abort,
unload drain, dead-provider auto-eviction, and ModelRouter shutdown drain."""
from __future__ import annotations

import socket
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from heylook_llm.config import ChatMessage, ChatRequest, GGUFModelConfig, ModelConfig
from heylook_llm.providers.abort import AbortEvent
from heylook_llm.providers.base import BaseProvider
from heylook_llm.providers.common.generation_gate import GenerationGate
from heylook_llm.providers.llama_server_provider import LlamaServerProvider
from heylook_llm.router import ModelRouter
from heylook_llm.subprocess_lifecycle import terminate_process_group


def test_terminate_process_group_reaps_zombie_on_process_lookup_error(monkeypatch):
    wait_calls = []

    class _FakeProc:
        pid = 999999
        stdin = None

        def poll(self):
            return None

        def wait(self, timeout=None):
            wait_calls.append(timeout)
            return 0

    monkeypatch.setattr("os.getpgid", lambda _pid: (_ for _ in ()).throw(ProcessLookupError()))
    terminate_process_group(_FakeProc(), label="[TEST] child")
    assert wait_calls, "Expected proc.wait() to reap child even after ProcessLookupError"


def test_gguf_mid_prefill_abort_unblocks_socket_and_releases_gate():
    # Start a local TCP server that accepts a connection and stalls without sending headers
    # (simulating a long llama-server prefill).
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    server.listen(1)

    accepted = threading.Event()
    stop_server = threading.Event()

    def _serve():
        server.settimeout(3.0)
        try:
            conn, _ = server.accept()
            accepted.set()
            try:
                conn.recv(4096)
                stop_server.wait(timeout=5.0)
            finally:
                conn.close()
        except OSError:
            pass
        finally:
            server.close()

    t_srv = threading.Thread(target=_serve, daemon=True)
    t_srv.start()

    prov = LlamaServerProvider("gguf-abort-test", {"model_path": "/tmp/fake.gguf"}, verbose=False)
    prov._base_url = f"http://127.0.0.1:{port}"
    prov._gen_gate = GenerationGate()
    abort = AbortEvent()

    req = ChatRequest(
        model="gguf-abort-test",
        messages=[ChatMessage(role="user", content="hello")],
        max_tokens=16,
    )

    chunks = []
    errors = []
    t0 = time.monotonic()

    def _run_gen():
        try:
            chunks.extend(list(prov.create_chat_completion(req, abort_event=abort)))
        except Exception as exc:
            errors.append(exc)

    t_gen = threading.Thread(target=_run_gen)
    t_gen.start()
    assert accepted.wait(timeout=2.0), "Client never connected to mock llama-server"

    # Trigger cooperative abort while blocked inside getresponse() prefill
    abort.set()
    t_gen.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    stop_server.set()
    t_srv.join(timeout=2.0)

    assert not t_gen.is_alive(), "GGUF create_chat_completion remained blocked after abort_event.set()"
    assert elapsed < 2.0
    assert errors == []
    assert chunks == []
    # _gen_gate must be cleanly released
    assert (prov.generation_queue_stats() or {}).get("active", 0) == 0


def test_gguf_unload_drains_active_lease_before_clearing_base_url():
    prov = LlamaServerProvider("gguf-drain-test", {"model_path": "/tmp/fake.gguf"}, verbose=False)
    prov._base_url = "http://127.0.0.1:9999"

    entered = threading.Event()
    release = threading.Event()
    unload_done = threading.Event()

    def _hold():
        with prov.acquire_lease(op="generation"):
            entered.set()
            release.wait(timeout=2.0)
            # While lease is held, _base_url must NOT have been wiped by unload(drain=True)
            assert prov._base_url == "http://127.0.0.1:9999"

    t_hold = threading.Thread(target=_hold)
    t_hold.start()
    assert entered.wait(timeout=2.0)

    t_unload = threading.Thread(target=lambda: (prov.unload(drain=True), unload_done.set()))
    t_unload.start()
    time.sleep(0.05)
    assert not unload_done.is_set()
    assert prov._base_url == "http://127.0.0.1:9999"

    release.set()
    t_hold.join(timeout=2.0)
    t_unload.join(timeout=2.0)
    assert unload_done.is_set()
    assert prov._base_url is None
    assert prov.is_alive() is False


def test_router_auto_evicts_dead_provider_and_reloads(monkeypatch):
    router = ModelRouter.__new__(ModelRouter)
    router.providers = OrderedDict()
    router._last_used_ts = {}
    router.cache_lock = threading.RLock()
    router.loading_locks = {}
    router.loading_locks_lock = threading.Lock()
    router._loading = {}
    router._shutting_down = False
    router.max_loaded_models = 2
    router._reservation_wait_timeout = 5.0
    router.log_level = 20
    router.memory_manager = None

    dead_unloaded = []

    class _DeadProvider(BaseProvider):
        provider_name = "gguf"

        def load_model(self):
            pass

        def create_chat_completion(self, request, abort_event=None):
            yield "ok"

        def get_metrics(self):
            return None

        def is_alive(self) -> bool:
            return False

        def unload(self, *, drain: bool = True):
            dead_unloaded.append(drain)
            self.mark_unloaded()

    dead = _DeadProvider("m-dead", {}, verbose=False)
    router.providers["m-dead"] = dead
    router._last_used_ts["m-dead"] = time.time()

    # _check_cache must auto-evict the dead provider and return None so caller reloads
    assert router._check_cache("m-dead") is None
    assert "m-dead" not in router.providers
    assert dead_unloaded == [False]


def test_router_unload_all_prevents_inflight_load_from_publishing(monkeypatch):
    router = ModelRouter.__new__(ModelRouter)
    router.providers = OrderedDict()
    router._last_used_ts = {}
    router.cache_lock = threading.RLock()
    router.loading_locks = {}
    router.loading_locks_lock = threading.Lock()
    router._loading = {}
    router._shutting_down = False
    router.max_loaded_models = 2
    router._reservation_wait_timeout = 5.0
    router.log_level = 20
    router.memory_manager = None

    cfg = ModelConfig(
        id="slow-gguf",
        provider="gguf",
        config=GGUFModelConfig(model_path="/tmp/fake.gguf"),
    )
    router.app_config = SimpleNamespace(
        models=[cfg],
        get_model_config=lambda mid: cfg if mid == "slow-gguf" else None,
    )

    load_started = threading.Event()
    allow_load_finish = threading.Event()
    unloaded_post_shutdown = []

    class _SlowGGUF(BaseProvider):
        provider_name = "gguf"

        def load_model(self):
            load_started.set()
            allow_load_finish.wait(timeout=3.0)

        def create_chat_completion(self, request, abort_event=None):
            yield "ok"

        def get_metrics(self):
            return None

        def unload(self, *, drain: bool = True):
            unloaded_post_shutdown.append(drain)
            self.mark_unloaded()

    import heylook_llm.providers.llama_server_provider as lsp_mod

    monkeypatch.setattr(lsp_mod, "LlamaServerProvider", _SlowGGUF)

    errors = []

    def _loader():
        try:
            router.get_provider("slow-gguf")
        except Exception as exc:
            errors.append(exc)

    t_load = threading.Thread(target=_loader)
    t_load.start()
    assert load_started.wait(timeout=2.0)

    t_shutdown = threading.Thread(target=router.unload_all)
    t_shutdown.start()
    time.sleep(0.05)
    allow_load_finish.set()
    t_load.join(timeout=3.0)
    t_shutdown.join(timeout=3.0)

    assert "slow-gguf" not in router.providers
    assert not router._loading
    assert errors and "shut down" in str(errors[0]).lower()
    assert unloaded_post_shutdown, "In-flight provider must be unloaded instead of published post-shutdown"
