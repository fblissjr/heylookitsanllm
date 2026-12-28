# tests/unit/test_conversation_generate.py
"""Contract for POST/DELETE /v1/conversations/{id}/generate.

Runs the generate router on a minimal FastAPI app with an in-memory store and
a fake router/provider -- no server, no models. Pins the Phase 1 invariants
(plan_chat_orchestration.md):

- the store IS the request (system prompt + params + rows reach the provider)
- append persists the user turn, then the assistant turn; regenerate and
  continue commit their truncation ONLY together with the produced row
- the final heylook_saved event carries the authoritative stored rows
- an empty generation leaves the thread untouched (no truncation)
- one active generation per conversation (409), DELETE aborts / 404s

NOT covered here (needs a live server / real concurrency): persistence on a
mid-stream client disconnect. The mechanism (detached task in the stream
generator's finally) is exercised only by code review + the e2e suite once
the v3 cutover lands.
"""

import asyncio
import time

import pytest

from heylook_llm.providers.common.generation_gate import ModelBusyError
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from heylook_llm import db
from heylook_llm.config import AppConfig
from heylook_llm.conversation_api import conversation_router
from heylook_llm.conversation_generate_api import (
    _ACTIVE, _Run, _pump, _subscribe, generate_router,
    install_generation_in_progress_handler)
from heylook_llm.providers.abort import AbortEvent
from heylook_llm.providers.base import BaseProvider, GenerationChunk
from helpers.sse import sse_events, streamed_text


TEST_MODELS = {
    "models": [
        {
            "id": "fake-model",
            "provider": "mlx",
            "enabled": True,
            "config": {"model_path": "/fake/model", "modalities": ["text"]},
        },
        {
            # thinking + vision caps, for the cap-gating tests
            "id": "fake-capable",
            "provider": "mlx",
            "enabled": True,
            "config": {"model_path": "/fake/capable", "modalities": ["text", "vision"],
                       "enable_thinking": True},
        },
    ],
    "max_loaded_models": 1,
}


class FakeProvider(BaseProvider):
    """Yields canned chunks; records the request it was driven with."""

    provider_name = "mlx"

    def __init__(self, model_id="fake-model", chunks=("Hello", " world")):
        super().__init__(model_id, {"model_path": "/fake/model", "modalities": ["text"]}, False)
        self.chunks = chunks
        self.last_request = None
        # Seconds per chunk. Default 0 keeps every existing test instant; the
        # detached-run tests need a generation that is still going when they
        # look at it. This is a SYNC generator driven on an executor thread,
        # so a plain sleep is the right blocking call.
        self.chunk_delay = 0.0

    def load_model(self):
        pass

    def template_info(self):
        return None  # pass-through parser

    def render_prompt(self, request):
        # A legible stand-in for a chat template: one line per message,
        # thinking rendered as an explicit block so a test can see it.
        self.last_render = request
        lines = []
        for m in request.messages:
            body = m.content if isinstance(m.content, str) else "<parts>"
            if m.role == "assistant" and m.thinking:
                body = f"<think>{m.thinking}</think>{body}"
            lines.append(f"<|{m.role}|>{body}")
        if not request.is_continuation():
            lines.append("<|assistant|>")
        return "\n".join(lines)

    def create_chat_completion(self, request, abort_event=None):
        self.last_request = request

        def gen():
            for i, text in enumerate(self.chunks):
                if self.chunk_delay:
                    time.sleep(self.chunk_delay)
                yield GenerationChunk(text=text, token=i)
        return gen()


class FakeRouter:
    def __init__(self, provider: FakeProvider):
        self.app_config = AppConfig(**TEST_MODELS)
        self.provider = provider
        # Residency, for the prompt preview: it renders ONLY a loaded model
        # (never loads one), so the fixture says which ids are resident.
        self.loaded_ids = {"fake-model", "fake-capable"}

    def get_loaded_models(self):
        return {mid: self.provider for mid in self.loaded_ids}

    def get_provider(self, model_id):
        from heylook_llm.router import ModelNotFound
        if not self.app_config.get_model_config(model_id):
            raise ModelNotFound(f"Model '{model_id}' not found or not enabled")
        return self.provider


def saved_event(text: str) -> dict:
    for ev, data in sse_events(text):
        if ev == "heylook_saved":
            return data
    raise AssertionError(f"no heylook_saved event in stream:\n{text}")


@pytest_asyncio.fixture
async def ctx():
    provider = FakeProvider()
    app = FastAPI()
    app.include_router(conversation_router)
    app.include_router(generate_router)
    install_generation_in_progress_handler(app)
    app.state.db = await db.get_connection(path=":memory:")
    app.state.router_instance = FakeRouter(provider)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, app.state.db, provider
    _ACTIVE.clear()  # a failed test must not leak a claim into the next one
    await app.state.db.close()


async def make_conv(store, *messages, system_prompt=None, params=None, system_media=None):
    conv = await db.create_conversation(
        store, title="t", model_id="fake-model",
        system_prompt=system_prompt, params=params or {}, system_media=system_media)
    rows = []
    for role, content in messages:
        rows.append(await db.append_message(store, conv["id"], role=role, content=content))
    return conv, rows


@pytest.mark.unit
class TestAppend:
    @pytest.mark.asyncio
    async def test_append_persists_user_and_assistant(self, ctx):
        client, store, provider = ctx
        conv, _ = await make_conv(store)
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "hi there"})
        assert res.status_code == 200
        data = saved_event(res.text)
        assert data["end_reason"] == "complete"
        roles = [(m["role"], m["content"]) for m in data["messages"]]
        assert roles == [("user", "hi there"), ("assistant", "Hello world")]
        # the store agrees (authoritative rows are STORED rows)
        stored = await db.get_conversation(store, conv["id"])
        assert stored is not None
        assert [(m["role"], m["content"]) for m in stored["messages"]] == roles
        assert [m["position"] for m in stored["messages"]] == [0, 1]

    @pytest.mark.asyncio
    async def test_the_assistant_row_keeps_content_free_stats(self, ctx):
        """The saved row and every later read carry the stats line's numbers
        (plan W5): counts, rates and tokens -- never a sentence."""
        from heylook_llm.providers.base import CacheReport
        client, store, provider = ctx
        base = provider.create_chat_completion

        def with_cache(request, abort_event=None):
            yield from base(request, abort_event)
            yield GenerationChunk(text="", prompt_tokens=40, generation_tokens=2,
                                  cache=CacheReport(prompt_tokens=40, cached_tokens=0,
                                                    outcome="miss", cause="cold",
                                                    reason="a sentence, not kept"))
        provider.create_chat_completion = with_cache
        conv, _ = await make_conv(store)
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "hi"})
        saved = saved_event(res.text)["messages"][-1]["stats"]
        stored = (await db.get_conversation(store, conv["id"]))["messages"][-1]["stats"]
        assert saved == stored
        assert stored["cache"]["cause"] == "cold" and stored["output_tokens"] == 2

        def leaves(node):
            if isinstance(node, dict):
                for v in node.values():
                    yield from leaves(v)
            else:
                yield node
        for leaf in leaves(stored):
            assert leaf is None or isinstance(leaf, (int, float)) or (
                isinstance(leaf, str) and leaf.isidentifier()), leaf

    @pytest.mark.asyncio
    async def test_store_is_the_request(self, ctx):
        client, store, provider = ctx
        conv, _ = await make_conv(
            store, ("user", "earlier turn"),
            system_prompt="be terse", params={"temperature": 0.4, "max_tokens": 64})
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append"})
        assert res.status_code == 200
        req = provider.last_request
        assert req is not None
        assert req.messages[0].role == "system" and req.messages[0].content == "be terse"
        assert req.messages[1].content == "earlier turn"
        assert req.temperature == 0.4 and req.max_tokens == 64
        assert req.model == "fake-model"

    @pytest.mark.asyncio
    async def test_append_empty_conversation_400(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append"})
        assert res.status_code == 400

    @pytest.mark.asyncio
    async def test_unknown_conversation_404(self, ctx):
        client, _, _ = ctx
        res = await client.post("/v1/conversations/nope/generate",
                                json={"mode": "append", "user_content": "x"})
        assert res.status_code == 404


@pytest.mark.unit
class TestRegenerate:
    @pytest.mark.asyncio
    async def test_regenerate_replaces_tail_atomically(self, ctx):
        client, store, provider = ctx
        conv, rows = await make_conv(
            store, ("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "regenerate", "message_id": rows[1]["id"]})
        assert res.status_code == 200
        stored = await db.get_conversation(store, conv["id"])
        assert stored is not None
        got = [(m["role"], m["content"], m["position"]) for m in stored["messages"]]
        # q1 survives; a1, q2, a2 replaced by the fresh assistant turn at position 1
        assert got == [("user", "q1", 0), ("assistant", "Hello world", 1)]
        # the prompt saw only what precedes the anchor
        assert [m.content for m in provider.last_request.messages] == ["q1"]

    @pytest.mark.asyncio
    async def test_regenerate_first_message_400(self, ctx):
        client, store, _ = ctx
        conv, rows = await make_conv(store, ("user", "q1"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "regenerate", "message_id": rows[0]["id"]})
        assert res.status_code == 400

    @pytest.mark.asyncio
    async def test_unknown_anchor_404(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store, ("user", "q1"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "regenerate", "message_id": "missing"})
        assert res.status_code == 404

    @pytest.mark.asyncio
    async def test_empty_generation_leaves_thread_untouched(self, ctx):
        client, store, provider = ctx
        provider.chunks = ()  # model produces nothing
        conv, rows = await make_conv(
            store, ("user", "q1"), ("assistant", "a1"), ("user", "q2"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "regenerate", "message_id": rows[1]["id"]})
        assert res.status_code == 200
        assert saved_event(res.text)["messages"] == []
        stored = await db.get_conversation(store, conv["id"])
        assert stored is not None
        # the commit-together rule: no output, no truncation
        assert [(m["role"], m["content"]) for m in stored["messages"]] == [
            ("user", "q1"), ("assistant", "a1"), ("user", "q2")]


@pytest.mark.unit
class TestContinue:
    @pytest.mark.asyncio
    async def test_continue_merges_onto_anchor(self, ctx):
        client, store, _ = ctx
        conv, rows = await make_conv(
            store, ("user", "q1"), ("assistant", "partial"), ("user", "stale tail"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "continue", "message_id": rows[1]["id"]})
        assert res.status_code == 200
        data = saved_event(res.text)
        assert [(m["role"], m["content"]) for m in data["messages"]] == [
            ("assistant", "partialHello world")]
        stored = await db.get_conversation(store, conv["id"])
        assert stored is not None
        # anchor absorbed the continuation; the stale tail is gone; NO new row
        assert [(m["role"], m["content"], m["id"]) for m in stored["messages"]] == [
            ("user", "q1", rows[0]["id"]),
            ("assistant", "partialHello world", rows[1]["id"])]

    @pytest.mark.asyncio
    async def test_continue_from_a_stopped_thought_resumes_inside_the_block(self, ctx):
        """The anchor carries thinking and NO content (a reply stopped
        mid-thought, the row the Stop button persists). The provider must
        see that thinking on the trailing assistant message -- that is what
        both engines resolve to 'resume inside the thinking block' -- and
        the merged row must read as ONE trace, not the old one with a fresh
        one glued on."""
        client, store, provider = ctx
        provider.chunks = (" and then some",)
        conv, rows = await make_conv(store, ("user", "think hard"))
        anchor = await db.append_message(
            store, conv["id"], role="assistant", content="", thinking="The user says")
        assert anchor is not None
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "continue", "message_id": anchor["id"]})
        assert res.status_code == 200
        req = provider.last_request
        assert req is not None and req.is_continuation()
        assert req.messages[-1].role == "assistant"
        assert req.messages[-1].thinking == "The user says"
        assert req.messages[-1].content == ""
        stored = await db.get_conversation(store, conv["id"])
        assert stored is not None
        # FakeProvider yields plain text; the pass-through parser files it as
        # content -- what matters here is that the thinking column survived
        # the merge untouched and the row is still the anchor.
        last = stored["messages"][-1]
        assert last["id"] == anchor["id"]
        assert last["thinking"] == "The user says"
        assert last["content"] == " and then some"

    @pytest.mark.asyncio
    async def test_history_assistant_rows_carry_their_thinking(self, ctx):
        client, store, provider = ctx
        conv, rows = await make_conv(store, ("user", "q1"))
        await db.append_message(store, conv["id"], role="assistant",
                                content="a1", thinking="t1")
        await db.append_message(store, conv["id"], role="user", content="q2")
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append"})
        assert res.status_code == 200
        req = provider.last_request
        assert [(m.role, m.thinking) for m in req.messages] == [
            ("user", None), ("assistant", "t1"), ("user", None)]

    @pytest.mark.asyncio
    async def test_continue_requires_message_id(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store, ("user", "q1"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "continue"})
        assert res.status_code == 400


@pytest.mark.unit
class TestArbitration:
    @pytest.mark.asyncio
    async def test_second_generate_409(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store, ("user", "q1"))
        _ACTIVE[conv["id"]] = _Run(AbortEvent())  # simulate an in-flight generation
        try:
            res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                    json={"mode": "append", "user_content": "x"})
            assert res.status_code == 409
            assert res.json()["error"]["code"] == "generation_in_progress"
        finally:
            _ACTIVE.pop(conv["id"], None)

    @pytest.mark.asyncio
    async def test_delete_aborts_active(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        ev = AbortEvent()
        _ACTIVE[conv["id"]] = _Run(ev)
        try:
            res = await client.delete(f"/v1/conversations/{conv['id']}/generate")
            assert res.status_code == 200
            assert ev.is_set()
        finally:
            _ACTIVE.pop(conv["id"], None)

    @pytest.mark.asyncio
    async def test_generation_status_follows_the_active_run(self, ctx):
        """The cheap question a page asks while it waits for a run it is not
        subscribed to. It must agree with the conversation's own `generating`."""
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        url = f"/v1/conversations/{conv['id']}/generate"
        assert (await client.get(url)).json() == {"conversation_id": conv["id"], "generating": False}
        _ACTIVE[conv["id"]] = _Run(AbortEvent())
        try:
            assert (await client.get(url)).json() == {"conversation_id": conv["id"], "generating": True}
            assert (await client.get(f"/v1/conversations/{conv['id']}")).json()["generating"] is True
        finally:
            _ACTIVE.pop(conv["id"], None)
        assert (await client.get(url)).json()["generating"] is False

    @pytest.mark.asyncio
    async def test_reasoning_end_signals_the_active_run_only(self, ctx):
        """Answers like the request route ({signalled}), 404 when nothing runs."""
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        url = f"/v1/conversations/{conv['id']}/generate/reasoning-end"
        assert (await client.post(url)).status_code == 404
        ev = AbortEvent()
        _ACTIVE[conv["id"]] = _Run(ev)
        try:
            res = await client.post(url)
            assert res.status_code == 200
            assert res.json() == {"signalled": 1, "conversation_id": conv["id"]}
            assert ev.pop_end_reasoning() and not ev.is_set()
        finally:
            _ACTIVE.pop(conv["id"], None)

    @pytest.mark.asyncio
    async def test_the_conversation_list_names_an_active_run(self, ctx):
        """A run nobody is subscribed to must still be visible and stoppable.

        Without this the disconnect fix trades a truncation bug for a runaway
        one: a generation that survives the client walking away, with no
        surface that admits it is running.
        """
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        ev = AbortEvent()
        _ACTIVE[conv["id"]] = _Run(ev)
        try:
            listed = (await client.get("/v1/conversations")).json()["conversations"]
            assert any(c["id"] == conv["id"] and c["generating"] for c in listed), \
                "an active run is invisible in the conversation list"
            body = (await client.get(f"/v1/conversations/{conv['id']}")).json()
            assert body["generating"] is True
            assert (await client.delete(
                f"/v1/conversations/{conv['id']}/generate")).status_code == 200
            assert ev.is_set(), "Stop did not reach a run with no subscriber"
        finally:
            _ACTIVE.pop(conv["id"], None)

    @pytest.mark.asyncio
    async def test_idle_conversation_is_not_marked_generating(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        listed = (await client.get("/v1/conversations")).json()["conversations"]
        assert all(c["generating"] is False for c in listed)

    @pytest.mark.asyncio
    async def test_delete_without_active_404(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        res = await client.delete(f"/v1/conversations/{conv['id']}/generate")
        assert res.status_code == 404

    @pytest.mark.asyncio
    async def test_claim_released_after_stream(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "x"})
        assert res.status_code == 200
        assert conv["id"] not in _ACTIVE

    @pytest.mark.asyncio
    async def test_claim_released_on_early_failure(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store, ("user", "q1"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "regenerate", "message_id": "missing"})
        assert res.status_code == 404
        assert conv["id"] not in _ACTIVE


@pytest.mark.unit
class TestWireShape:
    @pytest.mark.asyncio
    async def test_messages_grammar_events_present(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "hi"})
        names = [ev for ev, _ in sse_events(res.text)]
        for expected in ("message_start", "content_block_start", "content_block_delta",
                         "content_block_stop", "message_delta", "message_stop", "heylook_saved"):
            assert expected in names, f"missing {expected} in {names}"
        # extension event is LAST -- the client's final state assignment
        assert names[-1] == "heylook_saved"

    @pytest.mark.asyncio
    async def test_model_override_reaches_provider_and_unknown_400(self, ctx):
        client, store, provider = ctx
        conv, _ = await make_conv(store, ("user", "q1"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "overrides": {"model": "nope"}})
        assert res.status_code == 400
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "overrides": {"model": "fake-model",
                                                                       "temperature": 0.9}})
        assert res.status_code == 200
        assert provider.last_request.temperature == 0.9

    @pytest.mark.asyncio
    async def test_stop_sequences_cut_the_stream_and_the_row_alike(self, ctx):
        """The one loop gives chat /v1/messages' stop sequences (v2.0.153):
        the streamed reply, the stop reason and the persisted row all end
        before the match."""
        client, store, provider = ctx
        provider.chunks = ("one two ", "ST", "OP three")
        conv, _ = await make_conv(store, ("user", "q1"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "stop_sequences": ["STOP"]})
        assert res.status_code == 200
        events = dict((ev, data) for ev, data in sse_events(res.text))
        assert events["message_delta"]["delta"] == {"stop_reason": "stop_sequence",
                                                    "stop_sequence": "STOP"}
        assert saved_event(res.text)["end_reason"] == "complete"
        stored = await db.get_conversation(store, conv["id"])
        assert stored["messages"][-1]["content"] == "one two "

    @pytest.mark.asyncio
    async def test_out_of_range_param_is_400_naming_it(self, ctx):
        """A stored value outside ChatRequest's bounds is the caller's value:
        a 400 naming the field, not the 500 a missing blob gets."""
        client, store, provider = ctx
        conv = await db.create_conversation(
            store, title="t", model_id="fake-model", params={"temperature": 7})
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "hi"})
        assert res.status_code == 400
        assert "temperature" in res.json()["detail"]


@pytest.mark.unit
class TestCapGating:
    """The server-side twin of v3's old samplerParams(caps) filter
    (_CAP_GATED): cap-gated keys stored on a conversation -- or sent as
    overrides -- must not reach a provider whose model lacks the cap.
    Added 2026-08-13: the e2e suite pins only that the WIRE is sampler-free;
    nothing pinned the gate itself (review finding)."""

    @pytest.mark.asyncio
    async def test_cap_gated_params_dropped_for_incapable_model(self, ctx):
        client, store, provider = ctx
        # fake-model: vision False, no enable_thinking -> no thinking/vision caps
        conv = await db.create_conversation(
            store, title="t", model_id="fake-model",
            params={"enable_thinking": True, "temperature": 0.5})
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "hi"})
        assert res.status_code == 200
        req = provider.last_request
        assert req is not None
        assert req.enable_thinking is None, "enable_thinking leaked to a non-thinking model"
        assert req.temperature == 0.5  # ungated keys still flow

    @pytest.mark.asyncio
    async def test_cap_gated_params_pass_for_capable_model(self, ctx):
        client, store, provider = ctx
        conv = await db.create_conversation(
            store, title="t", model_id="fake-capable",
            params={"enable_thinking": True})
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "hi"})
        assert res.status_code == 200
        req = provider.last_request
        assert req is not None
        assert req.enable_thinking is True

    @pytest.mark.asyncio
    async def test_overrides_are_cap_gated_too(self, ctx):
        client, store, provider = ctx
        conv = await db.create_conversation(store, title="t", model_id="fake-model")
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "hi",
                                      "overrides": {"enable_thinking": True, "temperature": 0.7}})
        assert res.status_code == 200
        req = provider.last_request
        assert req is not None
        assert req.enable_thinking is None, "an override bypassed the cap gate"
        assert req.temperature == 0.7


@pytest.mark.unit
class TestMessageAndMediaEndpoints:
    """The v7 HTTP surface: single-message DELETE and the media serve route."""

    IMAGE = {"type": "image",
             "source": {"type": "base64", "media_type": "image/png",
                        "data": "aGV5bG9vaw=="}}

    @pytest.mark.asyncio
    async def test_delete_one_message_leaves_neighbors(self, ctx):
        client, store, _ = ctx
        conv, rows = await make_conv(store, ("user", "q1"), ("assistant", "a1"), ("user", "q2"))
        res = await client.delete(f"/v1/conversations/{conv['id']}/messages/{rows[1]['id']}")
        assert res.status_code == 200
        got = await db.get_conversation(store, conv["id"])
        assert [m["content"] for m in got["messages"]] == ["q1", "q2"]

    @pytest.mark.asyncio
    async def test_delete_missing_message_404s(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store, ("user", "q1"))
        res = await client.delete(f"/v1/conversations/{conv['id']}/messages/ghost")
        assert res.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_409s_while_generating(self, ctx):
        client, store, _ = ctx
        conv, rows = await make_conv(store, ("user", "q1"))
        _ACTIVE[conv["id"]] = _Run(AbortEvent())
        try:
            res = await client.delete(f"/v1/conversations/{conv['id']}/messages/{rows[0]['id']}")
            assert res.status_code == 409
            # The generate route's envelope, so one `error.code` check covers
            # both 409s (a bare `detail` until v2.0.181).
            assert res.json()["error"]["code"] == "generation_in_progress"
        finally:
            _ACTIVE.pop(conv["id"], None)

    @pytest.mark.asyncio
    async def test_media_endpoint_serves_immutable_bytes(self, ctx):
        client, store, _ = ctx
        conv = await db.create_conversation(store, title="t", model_id="fake-model")
        row = await db.append_message(store, conv["id"], role="user", content=[self.IMAGE])
        url = row["content_blocks"][0]["source"]["url"]
        res = await client.get(url)
        assert res.status_code == 200
        assert res.content == b"heylook"
        assert res.headers["content-type"].startswith("image/png")
        # private (conversation media stays out of shared caches), immutable
        # (content-addressed), nosniff (the type is caller-derived)
        assert "immutable" in res.headers["cache-control"]
        assert "private" in res.headers["cache-control"]
        assert res.headers["x-content-type-options"] == "nosniff"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("claimed_type", [
        "text/html",
        "image/svg+xml",
        "IMAGE/SVG+XML; charset=utf-8",
    ])
    async def test_off_family_media_type_degrades_to_octet_stream(self, ctx, claimed_type):
        # A block claiming text/html or image/svg+xml would otherwise be SERVED
        # as same-origin active content -- stored XSS (FB-37). The write and
        # serve boundaries constrain the type to non-scriptable media and send
        # a sandbox CSP; unsafe claims degrade to octet-stream.
        client, store, _ = ctx
        conv = await db.create_conversation(store, title="t", model_id="fake-model")
        evil = {"type": "image",
                "source": {"type": "base64", "media_type": claimed_type,
                           "data": "PHNjcmlwdD5ib29tPC9zY3JpcHQ+"}}
        row = await db.append_message(store, conv["id"], role="user", content=[evil])
        res = await client.get(row["content_blocks"][0]["source"]["url"])
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("application/octet-stream")
        assert "sandbox" in res.headers["content-security-policy"]

    @pytest.mark.asyncio
    async def test_media_endpoint_404s_across_conversations(self, ctx):
        client, store, _ = ctx
        conv = await db.create_conversation(store, title="t", model_id="fake-model")
        other = await db.create_conversation(store, title="o", model_id="fake-model")
        row = await db.append_message(store, conv["id"], role="user", content=[self.IMAGE])
        media_id = row["content_blocks"][0]["source"]["media_id"]
        res = await client.get(f"/v1/conversations/{other['id']}/media/{media_id}")
        assert res.status_code == 404


@pytest.mark.unit
class TestMediaWire:
    """Schema v7: stored rows carry blob-backed url sources; the wire build
    must resolve them back to inline bytes (providers cannot fetch our own
    relative URLs)."""

    IMAGE = {"type": "image",
             "source": {"type": "base64", "media_type": "image/png",
                        "data": "aGV5bG9vaw=="}}

    @pytest.mark.asyncio
    async def test_blob_backed_image_reaches_the_wire_as_data_url(self, ctx):
        client, store, provider = ctx
        conv = await db.create_conversation(store, title="t", model_id="fake-capable")
        row = await db.append_message(
            store, conv["id"], role="user",
            content=[self.IMAGE, {"type": "text", "text": "what is this?"}])
        # precondition: the store externalized -- no base64 in the row
        assert row["content_blocks"][0]["source"]["type"] == "url"

        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append"})
        assert res.status_code == 200
        req = provider.last_request
        assert req is not None
        parts = req.messages[-1].content
        image_parts = [p for p in parts if getattr(p, "type", None) == "image_url"]
        assert len(image_parts) == 1
        # the original bytes, re-inlined from the blob
        assert image_parts[0].image_url.url == "data:image/png;base64,aGV5bG9vaw=="

    @pytest.mark.asyncio
    async def test_cap_dropped_media_is_counted_not_fetched(self, ctx):
        client, store, provider = ctx
        # conversation on the NON-vision default model
        conv = await db.create_conversation(store, title="t", model_id="fake-model")
        await db.append_message(
            store, conv["id"], role="user",
            content=[self.IMAGE, {"type": "text", "text": "see this?"}])
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append"})
        assert res.status_code == 200
        assert saved_event(res.text)["dropped_media"] == {"images": 1, "audio": 0}
        req = provider.last_request
        assert req is not None
        assert req.messages[-1].content == "see this?"  # text-only wire shape


@pytest.mark.unit
class TestClaimLeaks:
    @pytest.mark.asyncio
    async def test_busy_503_releases_the_claim(self, ctx):
        """The MODEL_BUSY 503 RETURNS (no raise), skipping the
        except-BaseException release -- the explicit pop on that path is
        what this pins (review finding 2026-08-13: leak = permanent 409)."""
        client, store, provider = ctx
        conv, _ = await make_conv(store, ("user", "q1"))

        def busy():
            raise ModelBusyError("MODEL_BUSY")
        provider.check_capacity = busy
        try:
            res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                    json={"mode": "append"})
            assert res.status_code == 503
            assert conv["id"] not in _ACTIVE, "the 503 path leaked the _ACTIVE claim"
            # and the conversation is immediately usable again
            del provider.check_capacity
            res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                    json={"mode": "append"})
            assert res.status_code == 200
        finally:
            if "check_capacity" in provider.__dict__:
                del provider.check_capacity


    @pytest.mark.asyncio
    async def test_a_finished_run_cannot_pop_a_NEWER_claim(self, ctx):
        """The stream's finally must release only ITS OWN claim.

        `_ACTIVE` is installed with an identity-guarded releaser and the code
        says so where the claim is made ("every release is identity-guarded so
        none can pop a NEWER generation's claim"), but the stream generator's
        own finally did a bare `_ACTIVE.pop(conv_id, None)` -- and that is the
        release most able to break the invariant, because it runs on a detached
        task that outlives the response by the whole length of an abandoned
        run.

        The consequence of popping someone else's claim is not a leak, it is
        the opposite and worse: run B is left with no entry, so `DELETE
        .../generate` 404s (B is unstoppable), `is_generating` reports idle so
        the composer offers Send, and a third POST passes the 409 gate and
        writes into the same conversation through the positional commit.

        Staged by having the PROVIDER swap the claim mid-generation, which is
        the real shape: something released A (the 60s watchdog, or response
        cleanup racing `started`) and B claimed the conversation while A was
        still running.
        """
        client, store, provider = ctx
        conv, _ = await make_conv(store, ("user", "q1"))
        newer = _Run(AbortEvent())

        def swap_mid_run(request, abort_event=None):
            def gen():
                yield GenerationChunk(text="Hello", token=0)
                _ACTIVE[conv["id"]] = newer   # the claim changed hands
                yield GenerationChunk(text=" world", token=1)
            return gen()
        provider.create_chat_completion = swap_mid_run
        try:
            res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                    json={"mode": "append"})
            assert res.status_code == 200
            assert _ACTIVE.get(conv["id"]) is newer, (
                "the finished run popped a NEWER generation's claim -- that run "
                "is now unstoppable and the conversation reports idle while it "
                "is still writing")
        finally:
            del provider.create_chat_completion
            _ACTIVE.pop(conv["id"], None)


@pytest.mark.unit
class TestDeclaredSpecialsAreAlwaysStripped:
    """Declared specials never reach the stream, the store, or the next prompt.

    v2.0.38 removed the `show_special_tokens` request field that could keep
    them, so the first two are now unconditional. The replay guard below is
    NOT redundant with that: `_UPDATABLE_MESSAGE_FIELDS` lets a user EDIT an
    assistant row, so a control token can still enter the store by hand, and
    the store IS the request. That is why these two seed their rows through
    the store rather than by generating them -- generation can no longer
    produce a row carrying a special, but an edit can.
    """

    SPECIAL = "<|im_end|>"

    @pytest_asyncio.fixture
    async def ctx_specials(self):
        """Same app as `ctx`, but the provider DECLARES a special and emits it
        -- the fake in `ctx` returns template_info() None (pass-through), where
        nothing is ever stripped and this pref could not be observed."""
        from heylook_llm.providers.common.template_info import ModelTemplateInfo

        class DeclaringProvider(FakeProvider):
            def __init__(self):
                super().__init__(chunks=("Hello", f" world{TestDeclaredSpecialsAreAlwaysStripped.SPECIAL}"))

            def template_info(self):
                return ModelTemplateInfo(
                    chat_template="",
                    special_tokens=frozenset([TestDeclaredSpecialsAreAlwaysStripped.SPECIAL]),
                    template_source="jinja",
                )

        provider = DeclaringProvider()
        app = FastAPI()
        app.include_router(conversation_router)
        app.include_router(generate_router)
        install_generation_in_progress_handler(app)
        app.state.db = await db.get_connection(path=":memory:")
        app.state.router_instance = FakeRouter(provider)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, app.state.db, provider
        _ACTIVE.clear()
        await app.state.db.close()

    @pytest.mark.asyncio
    async def test_generation_strips_from_both_the_stream_and_the_row(self, ctx_specials):
        """The stream and the saved row must agree: a reply is persisted exactly
        as it was parsed, so one parser built two ways would put markers on
        screen that the row does not have (or the reverse)."""
        client, store, _ = ctx_specials
        conv, _ = await make_conv(store, ("user", "q"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append"})
        assert res.status_code == 200
        assert self.SPECIAL not in streamed_text(res.text)
        assert saved_event(res.text)["messages"][-1]["content"] == "Hello world"

    @pytest.mark.asyncio
    async def test_stored_specials_do_not_come_back_as_prompt(self, ctx_specials):
        """The store IS the request, so a row that CARRIES a special is replayed
        into the next turn's prompt -- and a fast tokenizer encodes a declared
        special's string as the real control token, putting a turn boundary
        inside prior assistant content (code review finding, 2026-08-23).

        Seeded through the store, which is the reachable path since v2.0.38:
        generation always strips now, but `content` is user-updatable, so an
        edited assistant row can still carry one."""
        client, store, provider = ctx_specials
        conv, _ = await make_conv(store, ("user", "q1"),
                                  ("assistant", f"Hello world{self.SPECIAL}"))

        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append", "user_content": "q2"})
        assert res.status_code == 200
        replayed = [m for m in provider.last_request.messages if m.role == "assistant"]
        assert replayed, "the second turn replayed no assistant history"
        assert all(self.SPECIAL not in (m.content or "") for m in replayed), \
            f"the model was fed its own control token back: {[m.content for m in replayed]}"

    @pytest.mark.asyncio
    async def test_continue_prefill_never_ends_in_a_control_token(self, ctx_specials):
        """Worst case of the same bug: in continue mode the anchor row rides as
        the FINAL message with continue_final_message=True, so an unstripped
        row would make the prefill end on a turn boundary. Seeded through the
        store for the same reason as its sibling above."""
        client, store, provider = ctx_specials
        conv, rows = await make_conv(store, ("user", "q1"),
                                     ("assistant", f"Hello world{self.SPECIAL}"))
        anchor = rows[-1]
        assert self.SPECIAL in anchor["content"], "precondition: anchor carries a special"

        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "continue", "message_id": anchor["id"]})
        assert res.status_code == 200
        req = provider.last_request
        assert req.continue_final_message is True
        assert self.SPECIAL not in (req.messages[-1].content or "")

    @pytest.mark.asyncio
    async def test_user_text_is_left_alone(self, ctx_specials):
        """The strip is scoped to what the SERVER recorded unstripped. What a
        user typed keeps the semantics every other API surface gives it."""
        client, store, provider = ctx_specials
        conv, _ = await make_conv(store, ("user", f"keep {self.SPECIAL} mine"))
        res = await client.post(f"/v1/conversations/{conv['id']}/generate",
                                json={"mode": "append"})
        assert res.status_code == 200
        user_msgs = [m for m in provider.last_request.messages if m.role == "user"]
        assert any(self.SPECIAL in (m.content or "") for m in user_msgs)


@pytest.mark.unit
class TestRunOutlivesResponse:
    """The generation is the SERVER's, not the HTTP response's.

    These drive the mechanism directly rather than through the test client.
    That is not a shortcut -- httpx's ASGITransport runs the app to completion
    before it yields the first line, so a test that opens a stream, breaks out
    and calls it a disconnect never disconnects anything: the run has already
    finished. The first version of these tests did exactly that and passed
    while proving nothing.
    """

    @pytest.mark.asyncio
    async def test_pump_finishes_after_its_subscriber_leaves(self):
        run = _Run(AbortEvent())
        produced = []

        async def saga():
            for i in range(10):
                await asyncio.sleep(0.005)
                produced.append(i)
                yield f"event: tick\ndata: {i}\n\n"

        task = asyncio.create_task(_pump("c" * 8, run, saga()))
        sub = _subscribe(run)
        seen = []
        async for event_str in sub:
            seen.append(event_str)
            break
        await sub.aclose()  # the client went away

        await asyncio.wait_for(task, timeout=5)
        assert produced == list(range(10)), \
            f"the run stopped when its subscriber left (got {produced})"
        assert len(seen) == 1
        assert run.detached

    @pytest.mark.asyncio
    async def test_detached_run_does_not_grow_a_queue(self):
        """A run nobody drains must not accumulate its own output."""
        run = _Run(AbortEvent())

        async def saga():
            for i in range(500):
                yield f"event: tick\ndata: {i}\n\n"

        run.detached = True  # as if the subscriber had already gone
        await asyncio.wait_for(_pump("c" * 8, run, saga()), timeout=5)
        # Only the end-of-stream sentinel.
        assert run.queue.qsize() == 1
        assert run.queue.get_nowait() is None


@pytest.mark.unit
class TestDisconnectPolicy:
    """`abort_on_disconnect` is the whole behaviour switch; pin it both ways."""

    @staticmethod
    def _request(disconnected: bool):
        class _Req:
            async def is_disconnected(self):
                return disconnected
        return _Req()

    @pytest.mark.asyncio
    async def test_stateless_wires_still_abort_on_disconnect(self):
        # /v1/messages and /v1/chat/completions persist nothing, so a client
        # that leaves means the work has nowhere to go. This must not change.
        from heylook_llm.streaming_utils import async_generator_with_abort
        ev = AbortEvent()
        produced = []

        def gen():
            for i in range(50):
                time.sleep(0.005)
                produced.append(i)
                yield GenerationChunk(text=str(i), token=i)

        out = []
        async for chunk in async_generator_with_abort(
                gen(), self._request(True), ev):
            out.append(chunk)
        assert ev.is_set(), "a disconnect no longer aborts the stateless wire"
        assert len(produced) < 50, "generation ran to completion despite the abort"

    @pytest.mark.asyncio
    async def test_conversation_saga_keeps_going_when_the_client_leaves(self):
        from heylook_llm.streaming_utils import async_generator_with_abort
        ev = AbortEvent()
        produced = []

        def gen():
            for i in range(20):
                produced.append(i)
                yield GenerationChunk(text=str(i), token=i)

        out = []
        async for chunk in async_generator_with_abort(
                gen(), self._request(True), ev, abort_on_disconnect=False):
            out.append(chunk)
        assert not ev.is_set(), "a disconnect aborted a server-persisted run"
        assert produced == list(range(20)), \
            f"the run was truncated by the disconnect (got {len(produced)} chunks)"
        assert len(out) == 20


@pytest.mark.unit
class TestPromptPreview:
    """POST /{id}/prompt renders what generate would send, and persists
    nothing. Same builder as generate, so the preview can only be wrong
    where generate is wrong too."""

    @pytest.mark.asyncio
    async def test_append_preview_renders_the_unsaved_user_turn(self, ctx):
        client, store, provider = ctx
        conv, _ = await make_conv(store, ("user", "q1"), ("assistant", "a1"),
                                  system_prompt="be terse")
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt",
                                json={"mode": "append", "user_content": "q2 draft"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["prompt"] == ("<|system|>be terse\n<|user|>q1\n<|assistant|>a1\n"
                                  "<|user|>q2 draft\n<|assistant|>")
        assert body["continuation"] is None
        assert body["char_count"] == len(body["prompt"])
        # The model's own added tokens that occur, longest first; one that
        # does not occur is not listed.
        provider.added_tokens = lambda: frozenset({"<|user|>", "<|assistant|>", "<|tool|>"})
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt",
                                json={"mode": "append", "user_content": "q2 draft"})
        assert res.json()["markers"] == ["<|assistant|>", "<|user|>"]
        # nothing persisted
        stored = await db.get_conversation(store, conv["id"])
        assert stored is not None and len(stored["messages"]) == 2

    @pytest.mark.asyncio
    async def test_continue_preview_applies_unsaved_edits_and_names_the_resume(self, ctx):
        client, store, provider = ctx
        conv, rows = await make_conv(store, ("user", "q1"))
        anchor = await db.append_message(
            store, conv["id"], role="assistant", content="stale", thinking="old thought")
        assert anchor is not None
        # The editor's boxes: response cleared, thinking edited -- a resume.
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt", json={
            "mode": "continue", "message_id": anchor["id"],
            "edits": {"content": "", "thinking": "edited thought"}})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["continuation"] == "thinking"
        assert body["prompt"].endswith("<|assistant|><think>edited thought</think>")
        # Content kept -> continuing the content, thinking closed before it.
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt", json={
            "mode": "continue", "message_id": anchor["id"],
            "edits": {"content": "kept"}})
        assert res.json()["continuation"] == "content"
        assert res.json()["prompt"].endswith("<think>old thought</think>kept")
        stored = await db.get_conversation(store, conv["id"])
        assert stored is not None
        assert stored["messages"][-1]["content"] == "stale"  # edits never persisted

    @pytest.mark.asyncio
    async def test_edits_can_name_any_row_for_a_regenerate_preview(self, ctx):
        # A USER row being edited ahead of Save & Regenerate: the anchor is
        # the reply after it (excluded), and the edited text is overlaid on
        # the user row wherever it sits (v1.79.63).
        client, store, provider = ctx
        conv, rows = await make_conv(store, ("user", "old question"), ("assistant", "old answer"))
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt", json={
            "mode": "regenerate", "message_id": rows[1]["id"],
            "edits": {"message_id": rows[0]["id"], "content": "new question"}})
        assert res.status_code == 200, res.text
        assert res.json()["prompt"] == "<|user|>new question\n<|assistant|>"
        # An unknown edited row is a 404, not a silent no-op.
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt", json={
            "mode": "append", "edits": {"message_id": "nope", "content": "x"}})
        assert res.status_code == 404

    @pytest.mark.asyncio
    async def test_preview_never_loads_a_model(self, ctx):
        client, store, provider = ctx
        conv, _ = await make_conv(store, ("user", "q1"))
        client_app = client._transport.app  # type: ignore[attr-defined]
        client_app.state.router_instance.loaded_ids = set()
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt",
                                json={"mode": "append"})
        assert res.status_code == 409
        assert "not loaded" in res.json()["detail"]

    @pytest.mark.asyncio
    async def test_preview_validates_like_generate(self, ctx):
        client, store, _ = ctx
        conv, _ = await make_conv(store)
        assert (await client.post(f"/v1/conversations/{conv['id']}/prompt",
                                  json={"mode": "append"})).status_code == 400
        assert (await client.post(f"/v1/conversations/{conv['id']}/prompt",
                                  json={"mode": "continue"})).status_code == 400
        assert (await client.post("/v1/conversations/nope/prompt",
                                  json={"mode": "append"})).status_code == 404


class TestPreviewOverlayKeepsMedia:
    """The preview overlay must carry the editor's media, not just its text.

    The editor sends `edits.content` as a BLOCK LIST once the row it is
    editing holds media (v2.0.15). The overlay used to coerce whatever it got
    into a single text block, so a row whose generation would carry a picture
    previewed as if it carried none -- the preview being wrong about the one
    thing it exists to show, and wrong SILENTLY.
    """

    IMAGE = {"type": "image",
             "source": {"type": "base64", "media_type": "image/png",
                        "data": "aGV5bG9vaw=="}}

    @pytest.mark.asyncio
    async def test_block_form_edits_keep_the_image_on_the_wire(self, ctx):
        client, store, provider = ctx
        conv = await db.create_conversation(store, title="t", model_id="fake-capable")
        row = await db.append_message(
            store, conv["id"], role="user",
            content=[self.IMAGE, {"type": "text", "text": "what is this?"}])
        assert row is not None

        res = await client.post(f"/v1/conversations/{conv['id']}/prompt", json={
            "mode": "append",
            "edits": {"message_id": row["id"],
                      "content": [self.IMAGE, {"type": "text", "text": "edited"}]},
        })
        assert res.status_code == 200, res.text
        parts = provider.last_render.messages[-1].content
        assert [getattr(p, "type", None) for p in parts] == ["image_url", "text"]
        assert parts[1].text == "edited"

    @pytest.mark.asyncio
    async def test_string_edits_still_replace_the_row_with_text(self, ctx):
        # Removing the last attachment sends a plain string on purpose, and
        # that must still mean "this row is text now".
        client, store, provider = ctx
        conv = await db.create_conversation(store, title="t", model_id="fake-capable")
        row = await db.append_message(
            store, conv["id"], role="user",
            content=[self.IMAGE, {"type": "text", "text": "what is this?"}])
        assert row is not None

        res = await client.post(f"/v1/conversations/{conv['id']}/prompt", json={
            "mode": "append",
            "edits": {"message_id": row["id"], "content": "just text now"},
        })
        assert res.status_code == 200, res.text
        assert provider.last_render.messages[-1].content == "just text now"

    @pytest.mark.asyncio
    async def test_malformed_block_is_a_400_not_a_corrupt_render(self, ctx):
        client, store, _ = ctx
        conv = await db.create_conversation(store, title="t", model_id="fake-capable")
        row = await db.append_message(store, conv["id"], role="user", content="hi")
        assert row is not None
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt", json={
            "mode": "append",
            "edits": {"message_id": row["id"],
                      "content": [{"type": "image", "source": {"type": "nonsense"}}]},
        })
        assert res.status_code == 400


class TestPreviewNamesUnrenderableMedia:
    """A preview that omits the picture must SAY it omitted it.

    The MLX vision path renders through mlx-vlm and has no text-only render,
    so its preview is the text template alone -- a prompt with no image in it,
    under a heading promising it is what the model will see. Read plainly that
    says the image was lost, which is the opposite of the truth: it is sent.
    `unrendered_media` (sent, not shown) is deliberately a different field from
    `dropped_media` (not sent), because they are opposite statements.
    """

    IMAGE = {"type": "image",
             "source": {"type": "base64", "media_type": "image/png",
                        "data": "aGV5bG9vaw=="}}

    @pytest.mark.asyncio
    async def test_a_renderer_that_cannot_show_media_reports_it(self, ctx):
        client, store, provider = ctx
        provider.render_prompt_represents_media = False
        conv = await db.create_conversation(store, title="t", model_id="fake-capable")
        await db.append_message(store, conv["id"], role="user",
                                content=[self.IMAGE, {"type": "text", "text": "look"}])
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt",
                                json={"mode": "append"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["unrendered_media"] == {"images": 1, "audio": 0}
        # It is SENT: this is not a drop, and the two must not be conflated.
        assert not body["dropped_media"].get("images")

    @pytest.mark.asyncio
    async def test_a_renderer_that_shows_media_reports_nothing(self, ctx):
        client, store, provider = ctx
        provider.render_prompt_represents_media = True
        conv = await db.create_conversation(store, title="t", model_id="fake-capable")
        await db.append_message(store, conv["id"], role="user",
                                content=[self.IMAGE, {"type": "text", "text": "look"}])
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt",
                                json={"mode": "append"})
        assert res.status_code == 200, res.text
        assert res.json()["unrendered_media"] == {}

    @pytest.mark.asyncio
    async def test_cap_dropped_media_is_not_reported_as_unrendered(self, ctx):
        # The model cannot read it, so it never reaches the request -- that is
        # dropped_media's story, and unrendered_media must stay quiet or the
        # panel would claim the image is being sent.
        client, store, provider = ctx
        provider.render_prompt_represents_media = False
        conv = await db.create_conversation(store, title="t", model_id="fake-model")
        await db.append_message(store, conv["id"], role="user",
                                content=[self.IMAGE, {"type": "text", "text": "look"}])
        res = await client.post(f"/v1/conversations/{conv['id']}/prompt",
                                json={"mode": "append"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["dropped_media"]["images"] == 1
        assert body["unrendered_media"] == {}


@pytest.mark.unit
class TestWarm:
    """POST /{id}/warm prefills what the next generate feeds, and only when idle."""

    @pytest.mark.asyncio
    async def test_it_feeds_the_provider_what_generate_would(self, ctx):
        client, store, provider = ctx
        provider.background_warm = True
        conv, _ = await make_conv(
            store, ("user", "hi"), ("assistant", "yo"), system_prompt="Be kind.",
            params={"enable_thinking": True, "thinking_prefix": "Plan:"})
        url = f"/v1/conversations/{conv['id']}"
        over = {"overrides": {"model": "fake-capable"}}

        body = (await client.post(f"{url}/warm", json=over)).json()
        assert body["status"] == "warmed" and body["model"] == "fake-capable"
        warmed = provider.last_request
        assert warmed.warm_only and warmed.background
        assert warmed.thinking_prefix is None  # the next turn is the user's

        await client.post(f"{url}/generate", json={"user_content": "next", **over})
        sent = provider.last_request
        assert [m.model_dump() for m in sent.messages[:-1]] == [m.model_dump() for m in warmed.messages]
        assert sent.enable_thinking == warmed.enable_thinking is True
        assert len((await client.get(url)).json()["messages"]) == 4  # the warm stored nothing

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stored", [True, False], ids=["existing chat", "new chat"])
    async def test_staged_pictures_are_the_start_of_the_message_that_follows(self, ctx, stored):
        client, store, provider = ctx
        provider.background_warm = True

        def pic(b, **kw):
            return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b}, **kw}
        pics, avatar = [pic("AAAA", max_tokens=1120), pic("BBBB")], pic("CCCC")
        over = {"overrides": {"model": "fake-capable"}}
        params = {"enable_thinking": True, "thinking_prefix": "Plan:"}
        # The prompt's own picture reaches a new chat as a preset's stored blob.
        preset = await db.create_preset(store, name="p", system_prompt="Be kind.", system_media=[avatar])
        draft = {"system_prompt": "Be kind.", "system_media": preset["system_media"], "params": params}

        if stored:
            conv, _ = await make_conv(store, ("user", "hi"), ("assistant", "yo"), **draft)
            url = f"/v1/conversations/{conv['id']}/warm"
            body = {"staged": pics, **over}
        else:
            conv, url, body = None, "/v1/conversations/warm", {**draft, "staged": pics, **over}
        assert (await client.post(url, json=body)).json()["status"] == "warmed"
        warmed = provider.last_request
        assert warmed.open_final_user_turn and warmed.thinking_prefix is None
        assert not stored or len((await db.get_conversation(store, conv["id"]))["messages"]) == 2

        conv = conv or (await make_conv(store, **draft))[0]
        await client.post(f"/v1/conversations/{conv['id']}/generate", json={
            "user_content": [*pics, {"type": "text", "text": "Compare them."}], **over})
        sent = provider.last_request
        *head, last = [m.model_dump() for m in sent.messages]
        *warm_head, warm_last = [m.model_dump() for m in warmed.messages]
        assert head == warm_head
        assert last["content"][:-1] == warm_last["content"]
        assert last["content"][-1]["text"] == "Compare them."
        # A picture's own size setting is stored with it and reaches the engine.
        assert [p["image_url"].get("max_tokens") for p in last["content"] if "image_url" in p][-2:] == [1120, None]

        for broken in (pic("not base64!"), pic("AAAA", max_tokens=5)):
            assert (await client.post(url, json={**body, "staged": [broken]})).status_code == 400

    @pytest.mark.asyncio
    async def test_it_is_skipped_rather_than_loading_or_queueing(self, ctx):
        client, store, provider = ctx
        conv, _ = await make_conv(store, ("user", "hi"))
        empty, _ = await make_conv(store)

        async def reason(cid):
            body = (await client.post(f"/v1/conversations/{cid}/warm", json={})).json()
            assert body["status"] == "skipped" and provider.last_request is None
            return body["reason"]

        assert await reason(conv["id"]) == "unsupported"
        provider.background_warm = True
        assert await reason(empty["id"]) == "nothing_to_warm"
        _ACTIVE[conv["id"]] = _Run(AbortEvent())
        assert await reason(conv["id"]) == "busy"
        _ACTIVE.clear()
        client._transport.app.state.router_instance.loaded_ids = set()
        assert await reason(conv["id"]) == "not_loaded"
