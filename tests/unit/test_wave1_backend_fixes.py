"""Targeted regression tests for Wave 1 Part 1 backend, security, and tooling fixes."""
from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_tool_choice_instruction_appends_to_multimodal_system_content():
    from heylook_llm.tool_calling import _with_tool_choice_instruction

    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are helpful."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        },
        {"role": "user", "content": "hi"},
    ]
    out = _with_tool_choice_instruction(messages, "Call a tool.")
    assert len(out) == 2
    assert out[0]["role"] == "system"
    assert isinstance(out[0]["content"], list)
    assert len(out[0]["content"]) == 3
    assert out[0]["content"][-1]["text"].endswith("Call a tool.")
    # Original input list is not mutated.
    assert len(messages[0]["content"]) == 2


@pytest.mark.unit
def test_gguf_model_config_accepts_unload_after_idle_seconds():
    from heylook_llm.config import GGUFModelConfig

    cfg = GGUFModelConfig(model_path="/tmp/fake.gguf", unload_after_idle_seconds=120)
    assert cfg.unload_after_idle_seconds == 120


@pytest.mark.unit
@pytest.mark.asyncio
async def test_host_check_bounds_reported_hosts_and_sanitizes_logs(caplog):
    from heylook_llm.host_check import HostCheckMiddleware, _MAX_REPORTED_HOSTS

    async def inner_app(scope, receive, send):
        pass

    mw = HostCheckMiddleware(inner_app)
    sent: list[dict] = []

    async def send(msg):
        sent.append(msg)

    # Control chars / CRLF are sanitized in warning logs.
    with caplog.at_level("WARNING"):
        await mw({"type": "http", "headers": [(b"host", b"evil\r\nFAKE:123")]}, None, send)
    assert any("evil  fake" in rec.message for rec in caplog.records)
    assert all("\n" not in rec.message and "\r" not in rec.message for rec in caplog.records)

    # _reported never grows past _MAX_REPORTED_HOSTS.
    for i in range(_MAX_REPORTED_HOSTS + 20):
        await mw({"type": "http", "headers": [(b"host", f"bad-{i}.example.com".encode())]}, None, send)
    assert len(mw._reported) == _MAX_REPORTED_HOSTS


@pytest.mark.unit
def test_config_toml_posttool_accepts_override_only_and_rejects_bad_settings(tmp_path: Path):
    hook = ROOT / "scripts" / "hooks" / "config_toml_posttool.py"
    toml_path = tmp_path / "heylook.toml"

    # Valid override-only heylook.toml (no [[models]]).
    toml_path.write_text(
        'max_loaded_models = 1\n\n[scan]\nfolders = ["/tmp"]\n\n[settings]\nobservability_level = "off"\n',
        encoding="utf-8",
    )
    payload = json.dumps({"tool_input": {"file_path": str(toml_path)}})
    res = subprocess.run([sys.executable, str(hook)], input=payload, text=True, capture_output=True)
    assert res.returncode == 0, res.stderr

    # Invalid [settings] key is rejected with exit code 2.
    toml_path.write_text(
        'max_loaded_models = 1\n\n[settings]\nunknown_typo_key = true\n',
        encoding="utf-8",
    )
    res_bad = subprocess.run([sys.executable, str(hook)], input=payload, text=True, capture_output=True)
    assert res_bad.returncode == 2
    assert "unknown_typo_key" in res_bad.stderr


@pytest.mark.unit
def test_pipeline_recv_caps_length_and_blocks_traversal(tmp_path: Path):
    from heylook_llm.providers.common.mlx_pipeline import (
        _MAX_CONTROL_MSG_BYTES,
        _receive_file_from_sock,
        _recv_json_msg,
    )

    class _FakeSock:
        def __init__(self, data: bytes):
            self._buf = io.BytesIO(data)

        def recv(self, n: int) -> bytes:
            return self._buf.read(n)

    oversized = struct.pack("!Q", _MAX_CONTROL_MSG_BYTES + 1)
    with pytest.raises(ValueError, match="exceeds cap"):
        _recv_json_msg(_FakeSock(oversized))

    bad_meta = json.dumps({"name": "../escape.bin", "size": 4}).encode()
    sock = _FakeSock(struct.pack("!Q", len(bad_meta)) + bad_meta + b"1234")
    with pytest.raises(ValueError, match="Invalid relative filename"):
        _receive_file_from_sock(sock, tmp_path)


@pytest.mark.unit
def test_status_service_macos_checks_stdout_for_pid(monkeypatch, tmp_path: Path):
    from heylook_llm import service_manager

    plist = tmp_path / "Library" / "LaunchAgents" / "com.heylookllm.server.plist"
    plist.parent.mkdir(parents=True)
    plist.write_text("<plist/>")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    # Loaded but stopped: returncode=0, no "PID" in stdout, empty stderr.
    monkeypatch.setattr(
        service_manager.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout='{\n\t"Label" = "com.heylookllm.server";\n};\n', stderr=""),
    )
    assert service_manager.status_service_macos()["active"] is False

    # Running: stdout contains "PID".
    monkeypatch.setattr(
        service_manager.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout='{\n\t"PID" = 4242;\n};\n', stderr=""),
    )
    assert service_manager.status_service_macos()["active"] is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_continue_persist_result_preserves_media_blocks(tmp_path: Path):
    from heylook_llm import db
    from heylook_llm.conversation_generate_api import _persist_result

    store = db.Store(tmp_path / "conv.db")
    try:
        conv = await db.create_conversation(store, title="Media Continue", model_id="m1")
        msg = await db.append_message(
            store,
            conv["id"],
            role="assistant",
            content=[
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                {"type": "text", "text": "Part 1 "},
            ],
        )
        updated = await _persist_result(
            store,
            conv["id"],
            continue_row=msg,
            commit_after=msg["position"],
            content="Part 2",
            thinking=None,
            model_id="m1",
        )
        assert updated is not None
        types = [b["type"] for b in updated["content_blocks"]]
        assert "image" in types
        assert updated["content"] == "Part 1 Part 2"
    finally:
        await store.close()
