"""A stored `params` bag is validated where it is written (v2.0.184).

Every route that writes one -- conversation and preset, create and
update -- takes `schema.sampler_params.SamplerParams`. Before, any JSON object
was stored: an unknown key sat there unused, and a wrong-typed value was
accepted and then failed every generation on that document.
"""

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from heylook_llm import db
from heylook_llm.conversation_api import conversation_router
from heylook_llm.preset_api import preset_router


@pytest_asyncio.fixture
async def client():
    app = FastAPI()
    for router in (conversation_router, preset_router):
        app.include_router(router)
    app.state.db = await db.get_connection(path=":memory:")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    await app.state.db.close()


async def _write(client, route: str, params: dict):
    """One params write through `route`; returns (status, body)."""
    if route == "preset-create":
        r = await client.post("/v1/presets", json={"name": repr(params), "params": params})
    elif route == "preset-update":
        pid = (await client.post("/v1/presets", json={"name": "p" + repr(params)})).json()["id"]
        r = await client.put(f"/v1/presets/{pid}", json={"params": params})
    elif route == "conversation-create":
        r = await client.post("/v1/conversations", json={"params": params})
    else:
        cid = (await client.post("/v1/conversations", json={})).json()["id"]
        r = await client.put(f"/v1/conversations/{cid}", json={"params": params})
    return r.status_code, r.json()


ROUTES = ["preset-create", "preset-update", "conversation-create", "conversation-update"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_every_params_write_validates_the_bag(client, route):
    for bad, named in [({"temperature": 0.7, "made_up": 1}, "made_up"),
                       ({"top_p": "high"}, "top_p"),
                       ({"top_p": 1.5}, "top_p"),
                       ({"reasoning_effort": "two words"}, "reasoning_effort")]:
        status, body = await _write(client, route, bad)
        assert status == 422, f"{route} stored {bad}: {body}"
        assert named in str(body["detail"]), f"{route}: the 422 does not name {named!r}: {body}"

    status, body = await _write(client, route, {
        "temperature": 1, "enable_thinking": True, "reasoning_effort": "low",
        "thinking_budget_tokens": 3, "seed": None})
    assert status in (200, 201), body
    if "params" in body:
        assert body["params"] == {"temperature": 1.0, "enable_thinking": True,
                                  "reasoning_effort": "low", "thinking_budget_tokens": 3}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_params_patch_changes_only_the_keys_it_names(client):
    """A page that never loaded the document must not be able to erase it: the
    patch merges, null clears, and a refused patch leaves the row alone."""
    cid = (await client.post("/v1/conversations", json={
        "params": {"temperature": 0.7, "top_k": 40}})).json()["id"]
    url = f"/v1/conversations/{cid}"

    r = await client.put(url, json={"params_patch": {"temperature": None, "min_p": 0.05}})
    assert r.status_code == 200, r.text
    assert r.json()["params"] == {"top_k": 40, "min_p": 0.05}

    for bad, status in [({"params_patch": {"made_up": None}}, 422),
                        ({"params_patch": {"top_p": 1.5}}, 422),
                        ({"params_patch": {"top_k": 1}, "params": {}}, 400)]:
        assert (await client.put(url, json=bad)).status_code == status, bad
    assert (await client.get(url)).json()["params"] == {"top_k": 40, "min_p": 0.05}
