# tests/unit/test_response_format.py
"""Grammar-constrained `response_format` was removed from /v1/messages in v2.0.469.

Clients sending `response_format` on /v1/messages or /v1/cache/warm receive a
422 ValidationError pointing to `system` / composable text `addon` presets or
Anthropic `tools`. Audio encoding `response_format` on /v1/audio/speech is
unaffected.
"""
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from heylook_llm.config import ChatRequest
from heylook_llm.messages_api import messages_router
from heylook_llm.schema.messages import CacheWarmRequest, MessageCreateRequest

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


@pytest.mark.unit
def test_response_format_and_schema_absent_from_models():
    assert "response_format" not in MessageCreateRequest.model_fields
    assert "response_schema" not in ChatRequest.model_fields


@pytest.mark.unit
@pytest.mark.parametrize("fmt", [
    {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}},
    {"type": "json_object"},
    {"type": "text"},
    None,
])
def test_message_create_request_rejects_response_format(fmt):
    with pytest.raises(ValidationError, match="response_format"):
        MessageCreateRequest.model_validate({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": fmt,
        })


@pytest.mark.unit
def test_cache_warm_request_rejects_response_format():
    with pytest.raises(ValidationError, match="response_format"):
        CacheWarmRequest.model_validate({
            "model": "m",
            "system": "sys",
            "response_format": {"type": "json_object"},
        })


@pytest.mark.unit
def test_messages_endpoint_returns_422_for_response_format():
    app = FastAPI()
    app.include_router(messages_router)
    client = TestClient(app)
    resp = client.post(
        "/v1/messages",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
        },
    )
    assert resp.status_code == 422
    assert "response_format" in resp.text
