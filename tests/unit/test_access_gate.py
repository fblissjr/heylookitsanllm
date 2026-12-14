# tests/unit/test_access_gate.py
"""Unit tests for access-gate key resolution, TOML rejection, startup logging, and failure logs."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import subprocess
import sys
import types

from fastapi import FastAPI
import pytest
from starlette.testclient import TestClient

from heylook_llm.auth import (
    AccessGateMiddleware,
    access_config_view,
    clear_access_key,
    create_access_key,
    get_session_store,
    is_loopback_host,
    log_startup_access_state,
    manage_access_key,
    resolve_access_key,
    verify_api_key,
)
from heylook_llm.config import AppConfig
from heylook_llm.settings import SettingsSchema


@pytest.mark.unit
class TestKeyResolutionAndPermissions:
    def test_unset_by_default_when_env_and_file_absent(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)
        monkeypatch.delenv("HEYLOOK_API_KEY_FILE", raising=False)
        monkeypatch.setattr("heylook_llm.auth.DEFAULT_API_KEY_PATH", tmp_path / "nonexistent_api_key")

        state = resolve_access_key()
        assert state.enabled is False
        assert state.key is None
        assert state.source == "none"
        assert state.error is None

    def test_mode_600_and_400_files_succeed_and_env_overrides_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        key_file = tmp_path / "api_key"
        key_file.write_text("  file-secret-value \n", encoding="utf-8")
        key_file.chmod(0o600)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(key_file))

        state = resolve_access_key()
        assert state.enabled is True
        assert state.key == "file-secret-value"
        assert state.source == "file"
        assert state.error is None

        key_file.chmod(0o400)
        state_ro = resolve_access_key()
        assert state_ro.enabled is True
        assert state_ro.key == "file-secret-value"
        assert state_ro.error is None
        key_file.chmod(0o600)

        monkeypatch.setenv("HEYLOOK_API_KEY", "env-wins-secret")
        state_env = resolve_access_key()
        assert state_env.source == "env"
        assert state_env.key == "env-wins-secret"

    @pytest.mark.parametrize("bad_mode", [0o644, 0o640, 0o604, 0o666])
    def test_group_or_world_accessible_key_file_fails_closed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_mode: int
    ):
        key_file = tmp_path / "api_key"
        key_file.write_text("leaked-secret\n", encoding="utf-8")
        key_file.chmod(bad_mode)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(key_file))

        state = resolve_access_key()
        assert state.enabled is True
        assert state.key is None
        assert state.error is not None
        assert "chmod 600" in state.error

        with pytest.raises(RuntimeError, match="chmod 600"):
            log_startup_access_state("127.0.0.1", 8000)

        mini = FastAPI()
        mini.add_middleware(AccessGateMiddleware)

        @mini.get("/health")
        def _health():
            return {"status": "ok"}

        @mini.get("/login")
        def _login():
            return {"page": "login"}

        @mini.get("/css/app.css")
        def _css():
            return "body{}"

        @mini.get("/v1/models")
        def _models():
            return {"data": []}

        with TestClient(mini, raise_server_exceptions=False) as c:
            assert c.get("/health").status_code == 200
            assert c.get("/login").status_code == 200
            assert c.get("/css/app.css").status_code == 200
            res = c.get("/v1/models", headers={"x-api-key": "leaked-secret"})
            assert res.status_code == 503
            assert res.json()["error"]["code"] == "auth_misconfigured"

    def test_empty_or_missing_explicit_key_file_fails_closed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        empty_file = tmp_path / "empty_key"
        empty_file.write_text("   \n", encoding="utf-8")
        empty_file.chmod(0o600)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(empty_file))
        state_empty = resolve_access_key()
        assert state_empty.enabled is True
        assert state_empty.key is None
        assert state_empty.error is not None

        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(tmp_path / "missing_explicit"))
        state_missing = resolve_access_key()
        assert state_missing.enabled is True
        assert state_missing.key is None
        assert state_missing.error is not None

    def test_verify_api_key_handles_unicode_in_constant_time(self):
        assert verify_api_key("correct-key", "correct-key") is True
        assert verify_api_key("wrong-key", "correct-key") is False
        assert verify_api_key("🔑-unicode-attempt", "correct-key") is False
        assert verify_api_key("", "correct-key") is False
        assert verify_api_key("correct-key", "") is False

    def test_display_path_never_exposes_home_username(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        fake_home_key = Path.home() / ".heylook" / "api_key"
        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(fake_home_key))
        view = access_config_view()
        assert view["source_detail"] == "~/.heylook/api_key"


@pytest.mark.unit
class TestTomlRejectsApiKey:
    def test_app_config_forbids_api_key_in_heylook_toml(self):
        with pytest.raises(ValueError, match="api_key must not be stored in heylook.toml"):
            AppConfig(models=[], api_key="forbidden-in-toml")

    def test_settings_schema_forbids_api_key_in_settings_table(self):
        with pytest.raises(ValueError, match="api_key must not be stored in heylook.toml"):
            SettingsSchema(api_key="forbidden-in-settings")


@pytest.mark.unit
class TestStartupAndFailureVisibility:
    @pytest.mark.parametrize(
        "host, expected",
        [
            ("127.0.0.1", True),
            ("127.0.0.2", True),
            ("localhost", True),
            ("::1", True),
            ("[::1]", True),
            ("0.0.0.0", False),
            ("::", False),
            ("192.0.2.10", False),
        ],
    )
    def test_is_loopback_host(self, host: str, expected: bool):
        assert is_loopback_host(host) is expected

    def test_startup_logs_gate_state_and_warns_loudly_when_non_loopback_without_key(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        caplog.set_level(logging.INFO, logger="heylook_llm.auth")

        log_startup_access_state("127.0.0.1", 8000)
        assert any("Access gate: OFF" in r.message for r in caplog.records)
        assert not any("SECURITY WARNING" in r.message for r in caplog.records)

        caplog.clear()
        log_startup_access_state("0.0.0.0", 42193)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "SECURITY WARNING" in warnings[0].message
        assert "0.0.0.0:42193" in warnings[0].message

        caplog.clear()
        monkeypatch.setenv("HEYLOOK_API_KEY", "never-log-this-secret-value")
        log_startup_access_state("0.0.0.0", 42193)
        assert any("Access gate: ON (key source: env -> HEYLOOK_API_KEY)" in r.message for r in caplog.records)
        assert not any("SECURITY WARNING" in r.message for r in caplog.records)
        assert all("never-log-this-secret-value" not in r.message for r in caplog.records)

    def test_failed_attempts_log_path_and_peer_without_leaking_submitted_secret(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        monkeypatch.setenv("HEYLOOK_API_KEY", "real-server-secret")
        mini = FastAPI()
        mini.add_middleware(AccessGateMiddleware)

        @mini.get("/v1/models")
        def _models():
            return {"data": []}

        caplog.set_level(logging.WARNING, logger="heylook_llm.auth")
        with TestClient(mini, client=("192.0.2.99", 54321), raise_server_exceptions=False) as c:
            res = c.get(
                "/v1/models",
                headers={
                    "Authorization": "Bearer wrong-submitted-secret",
                    "X-Forwarded-For": "198.51.100.77",
                },
            )
            assert res.status_code == 401

        assert len(caplog.records) == 1
        msg = caplog.records[0].message
        assert "GET /v1/models" in msg
        assert "192.0.2.99:54321" in msg
        assert "xff=198.51.100.77" in msg
        assert "invalid_bearer_token" in msg
        assert "wrong-submitted-secret" not in msg
        assert "real-server-secret" not in msg


@pytest.mark.unit
class TestKeySubcommandLifecycle:
    def test_create_enforces_0600_under_permissive_umask_and_refuses_overwrite_without_rotate(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        key_file = tmp_path / "nested" / "api_key"
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(key_file))
        # Ensure zero external subprocess calls (no op, no pbcopy) on plain create/rotate/status
        monkeypatch.setattr(
            "heylook_llm.auth.subprocess.run",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected subprocess call")),
        )

        old_umask = os.umask(0o022)
        try:
            key1, written = create_access_key(rotate=False)
        finally:
            os.umask(old_umask)

        assert written == key_file
        assert key1.startswith("hlk_")
        assert len(key1) >= 40
        assert (key_file.stat().st_mode & 0o777) == 0o600
        assert resolve_access_key().key == key1
        assert list(key_file.parent.iterdir()) == [key_file]

        # Accidental re-run without --rotate refuses and leaves key1 intact
        with pytest.raises(FileExistsError, match="--rotate"):
            create_access_key(rotate=False)
        assert key_file.read_text(encoding="utf-8").strip() == key1

        rc_refused = manage_access_key(
            types.SimpleNamespace(action="create", rotate=False, copy=False)
        )
        assert rc_refused == 1
        assert key_file.read_text(encoding="utf-8").strip() == key1

        # Mint a browser session under key1, then rotate via CLI -> session is invalidated
        tok = get_session_store().create(key1)
        assert get_session_store().verify(tok, key1) is True

        rc_rotated = manage_access_key(
            types.SimpleNamespace(action="create", rotate=True, copy=False)
        )
        assert rc_rotated == 0
        key2 = key_file.read_text(encoding="utf-8").strip()
        assert key2 != key1
        assert key2.startswith("hlk_")
        assert (key_file.stat().st_mode & 0o777) == 0o600
        assert resolve_access_key().key == key2
        assert get_session_store().verify(tok, key2) is False
        assert list(key_file.parent.iterdir()) == [key_file]

    def test_create_refuses_symlink_target(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        victim = tmp_path / "victim.txt"
        victim.write_text("keep-me\n", encoding="utf-8")
        link = tmp_path / "api_key_link"
        link.symlink_to(victim)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(link))

        with pytest.raises(RuntimeError, match="symlink"):
            create_access_key(rotate=True)
        assert victim.read_text(encoding="utf-8") == "keep-me\n"

    def test_cli_status_copy_and_clear_report_only_gate_and_file_health(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        key_file = tmp_path / "api_key"
        monkeypatch.delenv("HEYLOOK_API_KEY", raising=False)

        # Unset -> OFF (single line, no external calls)
        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", "")
        assert manage_access_key(types.SimpleNamespace(action="status")) == 0
        off_out = capsys.readouterr()
        assert off_out.out.strip() == "Access gate: OFF (unset; run 'heylookllm key create --copy' to enable)"
        assert off_out.err == ""

        monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(key_file))
        copied_payloads: list[bytes] = []

        def _fake_run(cmd, *, input=None, check=False, **kwargs):
            assert cmd == ["pbcopy"]
            copied_payloads.append(input)
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr("heylook_llm.auth.subprocess.run", _fake_run)
        rc = manage_access_key(types.SimpleNamespace(action="create", rotate=False, copy=True))
        assert rc == 0
        captured = capsys.readouterr()
        created_key = key_file.read_text(encoding="utf-8").strip()
        assert copied_payloads == [created_key.encode("utf-8")]
        assert created_key not in captured.out
        assert created_key not in captured.err
        assert list(tmp_path.iterdir()) == [key_file]

        # status reports only gate state & file source without printing the key
        assert manage_access_key(types.SimpleNamespace(action="status")) == 0
        status_out = capsys.readouterr()
        assert status_out.out.strip().startswith("Access gate: ON (source: file -> ")
        assert "\n" not in status_out.out.strip()
        assert created_key not in status_out.out
        assert status_out.err == ""

        # Misconfigured permissions make status report MISCONFIGURED (exit 1)
        key_file.chmod(0o644)
        assert manage_access_key(types.SimpleNamespace(action="status")) == 1
        mis_out = capsys.readouterr()
        assert "Access gate: MISCONFIGURED" in mis_out.err
        assert "chmod 600" in mis_out.err
        assert created_key not in mis_out.err
        key_file.chmod(0o600)

        # clear removes file and turns gate back off
        existed, _ = clear_access_key()
        assert existed is True
        assert not key_file.exists()

    def test_server_cli_key_status_runs_fast_without_starting_uvicorn(self):
        env = {
            **os.environ,
            "HEYLOOK_API_KEY": "",
            "HEYLOOK_API_KEY_FILE": "",
        }
        proc = subprocess.run(
            [sys.executable, "-m", "heylook_llm.server", "key", "status"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stdout.strip() == "Access gate: OFF (unset; run 'heylookllm key create --copy' to enable)"


class TestLoginRateLimiter:
    def test_throttles_after_max_failures_and_resets_on_success_or_window_expiry(self):
        from heylook_llm.auth import CHILD_ENV_STRIPPED_SECRETS, LoginRateLimiter

        assert "HEYLOOK_API_KEY" in CHILD_ENV_STRIPPED_SECRETS
        assert "HEYLOOK_ADMIN_TOKEN" in CHILD_ENV_STRIPPED_SECRETS

        limiter = LoginRateLimiter(max_failures=3, window_seconds=60.0, max_peers=2)
        assert limiter.check("10.0.0.1", now=100.0) is None
        limiter.record_failure("10.0.0.1", now=100.0)
        limiter.record_failure("10.0.0.1", now=101.0)
        assert limiter.check("10.0.0.1", now=102.0) is None
        limiter.record_failure("10.0.0.1", now=102.0)

        retry = limiter.check("10.0.0.1", now=110.0)
        assert retry == 50
        # Other peers are unaffected.
        assert limiter.check("10.0.0.2", now=110.0) is None
        # Window expiry clears the block.
        assert limiter.check("10.0.0.1", now=161.0) is None

        # Explicit success clears failures immediately.
        for t in (200.0, 201.0, 202.0):
            limiter.record_failure("10.0.0.1", now=t)
        assert limiter.check("10.0.0.1", now=203.0) is not None
        limiter.record_success("10.0.0.1")
        assert limiter.check("10.0.0.1", now=203.0) is None

    def test_login_throttle_key_reads_forwarded_for_only_behind_a_loopback_proxy(self):
        """Behind a local proxy every client shares 127.0.0.1; the proxy-appended
        (rightmost) X-Forwarded-For entry separates them. A non-loopback peer's
        header is ignored, so a LAN client cannot pick its own bucket."""
        from heylook_llm.auth import login_throttle_key

        def scope(client, xff=None):
            headers = [(b"x-forwarded-for", xff.encode())] if xff else []
            return {"client": (client, 5000), "headers": headers}

        assert login_throttle_key(scope("127.0.0.1", "198.51.100.7")) == "forwarded:198.51.100.7"
        assert login_throttle_key(scope("::1", "203.0.113.9, 198.51.100.8")) == "forwarded:198.51.100.8"
        assert login_throttle_key(scope("127.0.0.1")) == "127.0.0.1"
        assert login_throttle_key(scope("127.0.0.1", "not-an-ip")) == "127.0.0.1"
        assert login_throttle_key(scope("192.0.2.50", "198.51.100.7")) == "192.0.2.50"

    def test_server_passes_proxy_headers_false_to_uvicorn(self):
        import inspect
        from heylook_llm import server

        src = inspect.getsource(server.main)
        assert "proxy_headers=False" in src


class TestSafeNextPath:
    def test_allows_same_origin_paths_and_rejects_open_redirects_and_loops(self):
        from heylook_llm.auth import safe_next_path

        assert safe_next_path("/") == "/"
        assert safe_next_path("/loom") == "/loom"
        assert safe_next_path("/loom?substrate=tuple&v=1") == "/loom?substrate=tuple&v=1"
        assert safe_next_path(None) == "/"
        assert safe_next_path("") == "/"
        assert safe_next_path("https://evil.example/loom") == "/"
        assert safe_next_path("//evil.example/loom") == "/"
        assert safe_next_path("/\\evil.example") == "/"
        assert safe_next_path("javascript:alert(1)") == "/"
        assert safe_next_path("/login") == "/"
        assert safe_next_path("/login?next=/loom") == "/"
        assert safe_next_path("/logout") == "/"
        assert safe_next_path("/loom\r\nSet-Cookie: a=b") == "/"
