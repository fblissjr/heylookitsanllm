"""Tests for canonical map_provider_error precedence and streaming stop_sequences + tools ordering."""
from __future__ import annotations

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from heylook_llm import db
from heylook_llm.busy_response import map_provider_error
from heylook_llm.config import MLXModelConfig, ModelConfig
from heylook_llm.conversation_generate_api import generate_router as conv_gen_router
from heylook_llm.messages_api import StreamingEventTranslator, messages_router
from heylook_llm.providers.base import InvalidGenerationRequest
from heylook_llm.providers.common.generation_gate import ModelBusyError
from heylook_llm.router import ModelNotFound


def test_map_provider_error_precedence():
    # InvalidGenerationRequest subclasses GenerationFailed(RuntimeError) -> must map to 400, not 500
    with pytest.raises(HTTPException) as exc_info:
        map_provider_error(InvalidGenerationRequest("STT model cannot generate text"))
    assert exc_info.value.status_code == 400

    with pytest.raises(HTTPException) as exc_info:
        map_provider_error(ModelNotFound("no-such-model"))
    assert exc_info.value.status_code == 400

    # ModelBusyError -> 503 JSONResponse
    resp = map_provider_error(ModelBusyError("MODEL_BUSY: queue full"))
    assert resp.status_code == 503

    # Generic RuntimeError -> 500
    with pytest.raises(HTTPException) as exc_info:
        map_provider_error(RuntimeError("load failed"))
    assert exc_info.value.status_code == 500

    # HTTPException passes through unchanged
    with pytest.raises(HTTPException) as exc_info:
        map_provider_error(HTTPException(status_code=422, detail="bad"))
    assert exc_info.value.status_code == 422


def _make_generation_test_app(tmp_path, exc_to_raise: Exception) -> FastAPI:
    app = FastAPI()
    app.include_router(messages_router)
    app.include_router(conv_gen_router)

    whisper_cfg = ModelConfig(
        id="whisper",
        provider="mlx",
        config=MLXModelConfig(model_path=str(tmp_path / "whisper")),
    )

    class _FakeAppConfig:
        def get_model_config(self, model_id: str):
            return whisper_cfg if model_id == "whisper" else None

    class _FakeRouter:
        app_config = _FakeAppConfig()

        def get_provider(self, model_id: str):
            raise exc_to_raise

        def get_model_config(self, model_id: str):
            return self.app_config.get_model_config(model_id)

    app.state.router_instance = _FakeRouter()
    app.state.db = db.Store(str(tmp_path / "conv.db"))
    return app


def test_invalid_generation_request_returns_400_on_all_three_routes(tmp_path):
    exc = InvalidGenerationRequest("Audio model 'whisper' does not support /v1/messages")
    app = _make_generation_test_app(tmp_path, exc)
    client = TestClient(app, raise_server_exceptions=False)

    # 1. POST /v1/messages
    r_msg = client.post(
        "/v1/messages",
        json={
            "model": "whisper",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r_msg.status_code == 400, r_msg.text
    assert "whisper" in r_msg.text

    # 2. POST /v1/cache/warm
    r_warm = client.post(
        "/v1/cache/warm",
        json={
            "model": "whisper",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r_warm.status_code == 400, r_warm.text
    assert "whisper" in r_warm.text

    # 3. POST /v1/conversations/{id}/generate
    # Create a conversation row first
    conv_id = "conv-test-400"
    app.state.db._conn.execute(
        "INSERT INTO conversations (id, title, model_id, created_at, updated_at) "
        "VALUES (?, 'test', 'whisper', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
        (conv_id,),
    )
    r_conv = client.post(
        f"/v1/conversations/{conv_id}/generate",
        json={"mode": "append", "user_content": "hi"},
    )
    assert r_conv.status_code == 400, r_conv.text
    assert "whisper" in r_conv.text

    app.state.db._conn.close()
    app.state.db._executor.shutdown(wait=True)


class _StubToolFilter:
    def __init__(self, feed_result=None, flush_result=None):
        self._feed_result = feed_result or ("", [])
        self._flush_result = flush_result or ("", [])

    def feed(self, text: str):
        return self._feed_result

    def flush(self):
        return self._flush_result


def test_streaming_stop_sequence_suppresses_trailing_tool_use_in_delta():
    tr = StreamingEventTranslator(
        message_id="msg_delta",
        model="test-model",
        stop_sequences=["STOP_HERE"],
        tool_filter=_StubToolFilter(
            feed_result=(
                "hello STOP_HERE trailing",
                [{"name": "get_weather", "arguments": {"city": "Austin"}}],
            )
        ),
    )
    events = tr.process_chunk("hello STOP_HERE <tool_call>...</tool_call>")
    joined = "".join(events)
    assert tr.stopped is True
    assert tr.stop_sequence == "STOP_HERE"
    assert tr.stop_reason == "stop_sequence"
    assert '"tool_use"' not in joined
    assert "get_weather" not in joined


def test_streaming_stop_sequence_suppresses_trailing_tool_use_in_flush():
    tr = StreamingEventTranslator(
        message_id="msg_flush",
        model="test-model",
        stop_sequences=["END_NOW"],
        tool_filter=_StubToolFilter(
            feed_result=("", []),
            flush_result=(
                "final END_NOW tail",
                [{"name": "run_sql", "arguments": {"q": "select 1"}}],
            ),
        ),
    )
    tr.process_chunk("buffered")
    events = tr.flush()
    joined = "".join(events)
    assert tr.stopped is True
    assert tr.stop_sequence == "END_NOW"
    assert tr.stop_reason == "stop_sequence"
    assert '"tool_use"' not in joined
    assert "run_sql" not in joined
