"""Contract tests for POST /v1/messages/branches."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from heylook_llm.messages_api import messages_router
from heylook_llm.providers.common.branch_runner import BranchGenerationChunk


class _FakeBranchProvider:
    def __init__(self):
        self.model_id = "fake-mlx"
        self.calls: list[tuple] = []

    def check_capacity(self) -> None:
        return None

    def get_tokenizer(self):
        return None

    def template_info(self):
        return None

    def effective_thinking(self, _req):
        return False

    def create_branch_completion(self, request, branch_overrides, abort_event=None):
        self.calls.append((request, branch_overrides, abort_event))
        n = len(branch_overrides)
        for bi in range(n):
            yield BranchGenerationChunk(
                branch_index=bi,
                text=f"arm{bi} hello STOP trailing",
                token=bi,
                prompt_tokens=12,
                generation_tokens=4,
            )
        for bi in range(n):
            if abort_event is not None and abort_event.is_set():
                yield BranchGenerationChunk(
                    branch_index=bi,
                    finish_reason="abort",
                    prompt_tokens=12,
                    generation_tokens=4,
                )
            else:
                yield BranchGenerationChunk(
                    branch_index=bi,
                    finish_reason="stop",
                    prompt_tokens=12,
                    generation_tokens=4,
                )


class _FakeGGUFProvider:
    def check_capacity(self) -> None:
        return None


def _make_app(provider) -> TestClient:
    app = FastAPI()
    app.state.router_instance = SimpleNamespace(
        get_provider=lambda _m: provider,
        models={},
    )
    app.include_router(messages_router)
    return TestClient(app)


@pytest.mark.contract
def test_messages_branches_non_stream_and_stop_sequences():
    prov = _FakeBranchProvider()
    client = _make_app(prov)
    resp = client.post(
        "/v1/messages/branches",
        json={
            "model": "fake-mlx",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
            "branches": [
                {"temperature": 0.9, "seed": 1, "stop_sequences": ["STOP"]},
                {"temperature": 1.1, "seed": 2},
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["type"] == "message_branches"
    assert len(body["branches"]) == 2
    assert body["branches"][0]["content"][0]["text"] == "arm0 hello "
    assert body["branches"][0]["stop_reason"] == "stop_sequence"
    assert body["branches"][0]["stop_sequence"] == "STOP"
    assert body["branches"][1]["content"][0]["text"] == "arm1 hello STOP trailing"
    assert body["branches"][1]["stop_reason"] == "end_turn"
    assert body["usage"]["output_tokens"] == 8


@pytest.mark.contract
def test_messages_branches_multiplexed_sse():
    prov = _FakeBranchProvider()
    client = _make_app(prov)
    with client.stream(
        "POST",
        "/v1/messages/branches",
        json={
            "model": "fake-mlx",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
            "branches": [
                {"temperature": 0.8},
                {"temperature": 1.2, "xtc_probability": 0.5, "top_n_sigma": 2.0},
            ],
        },
    ) as resp:
        assert resp.status_code == 200
        events = []
        cur_ev = None
        for line in resp.iter_lines():
            if line.startswith("event: "):
                cur_ev = line[7:]
            elif line.startswith("data: "):
                events.append((cur_ev, json.loads(line[6:])))
    ev_names = [e[0] for e in events]
    assert "branches_stop" in ev_names
    assert events[-1][0] == "branches_stop"
    assert events[-1][1]["branch_count"] == 2
    deltas = [d for name, d in events if name == "content_block_delta"]
    assert {d["branch_index"] for d in deltas} == {0, 1}


@pytest.mark.contract
def test_messages_branches_validation_and_refusals():
    client = _make_app(_FakeBranchProvider())
    # Too few branches (< 2)
    r1 = client.post(
        "/v1/messages/branches",
        json={"model": "fake-mlx", "messages": [{"role": "user", "content": "Hi"}], "branches": [{}]},
    )
    assert r1.status_code == 422

    # Too many branches (> 8)
    r2 = client.post(
        "/v1/messages/branches",
        json={"model": "fake-mlx", "messages": [{"role": "user", "content": "Hi"}], "branches": [{}] * 9},
    )
    assert r2.status_code == 422

    # Forbidden per-arm prefix field (`system` / `thinking`)
    r3 = client.post(
        "/v1/messages/branches",
        json={
            "model": "fake-mlx",
            "messages": [{"role": "user", "content": "Hi"}],
            "branches": [{"system": "nope"}, {}],
        },
    )
    assert r3.status_code == 422

    # layer_contrast > 0 refused
    r4 = client.post(
        "/v1/messages/branches",
        json={
            "model": "fake-mlx",
            "messages": [{"role": "user", "content": "Hi"}],
            "layer_contrast": 0.5,
            "branches": [{}, {}],
        },
    )
    assert r4.status_code == 400

    # GGUF provider lacking create_branch_completion refused
    gguf_client = _make_app(_FakeGGUFProvider())
    r5 = gguf_client.post(
        "/v1/messages/branches",
        json={"model": "fake-gguf", "messages": [{"role": "user", "content": "Hi"}], "branches": [{}, {}]},
    )
    assert r5.status_code == 400


@pytest.mark.contract
def test_messages_branches_disconnect_aborts_on_one_worker():
    """A client leaving mid-prefill stops the run, which stays on one thread."""
    from heylook_llm.messages_api import _stream_message_branches
    from heylook_llm.providers.abort import AbortEvent

    abort, started = AbortEvent(), threading.Event()
    threads, stopped_by_abort = set(), []

    def generation():
        for _ in range(8):
            threads.add(threading.get_ident())
            yield BranchGenerationChunk(branch_index=0, text="x", token=1)
        started.set()
        deadline = time.monotonic() + 5
        while not abort.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        stopped_by_abort.append(abort.is_set())

    async def run():
        async def consume():
            async for _ in _stream_message_branches(
                generation(), model="m", n_branches=2, arm_stops=[None, None],
                request_id="br-test", http_request=None, abort_event=abort,
                request_start_time=0.0,
                make_parser=lambda: None,
            ):
                pass

        task = asyncio.create_task(consume())
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert stopped_by_abort == [True]
    assert len(threads) == 1
