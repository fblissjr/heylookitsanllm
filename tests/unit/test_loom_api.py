"""Unit tests for the Loom opt-in SQLite persistence API (`/api/applets/loom/*`)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from heylook_llm.api import app
from heylook_llm.applets import loom_api


def _sample_weave(
    weave_id: str = "w_alpha_1",
    *,
    title: str = "First Weave",
    extra_nodes: int = 0,
    media_count: int = 0,
) -> dict:
    root_id = "root_1"
    nodes = {
        root_id: {
            "id": root_id,
            "parentId": None,
            "kind": "root",
            "blocks": [{"type": "text", "text": "The harbor fog rolled in."}],
            "arm": {"model": None, "substrate": "raw", "params": {}, "recipe": None},
            "meta": {},
            "createdAt": 1700000000000,
        }
    }
    for i in range(extra_nodes):
        nid = f"n_{i + 1}"
        nodes[nid] = {
            "id": nid,
            "parentId": root_id,
            "kind": "gen",
            "blocks": [{"type": "text", "text": f"Branch {i + 1}"}],
            "arm": {"model": "test-model", "substrate": "raw", "params": {}, "recipe": "Base"},
            "meta": {},
            "createdAt": 1700000000001 + i,
        }
    media = {
        f"m_{i}": {"mediaType": "image/png", "dataUrl": "data:image/png;base64,AAAA"}
        for i in range(media_count)
    }
    return {
        "version": 1,
        "id": weave_id,
        "title": title,
        "rootId": root_id,
        "activeId": root_id,
        "nodes": nodes,
        "media": media,
        "updatedAt": 1700000000000,
    }


@pytest.fixture()
def loom_db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "loom_data" / "loom.db"
    monkeypatch.setenv("HEYLOOK_LOOM_DB_PATH", str(db_path))
    return db_path


def test_lazy_db_creation_on_reads_and_delete(loom_db_path: Path):
    client = TestClient(app, base_url="http://127.0.0.1")

    assert not loom_db_path.exists()
    assert loom_api.get_loom_storage_summary() is None

    r_list = client.get("/api/applets/loom/weaves")
    assert r_list.status_code == 200
    assert r_list.json() == {"weaves": []}
    assert not loom_db_path.exists()

    r_get = client.get("/api/applets/loom/weaves/w_missing")
    assert r_get.status_code == 404
    assert not loom_db_path.exists()

    r_del = client.delete("/api/applets/loom/weaves/w_missing")
    assert r_del.status_code == 404
    assert not loom_db_path.exists()
    assert not loom_db_path.parent.exists()


def test_put_get_list_update_delete_roundtrip(loom_db_path: Path):
    client = TestClient(app, base_url="http://127.0.0.1")

    w1 = _sample_weave("w_one", title="Harbor Study", extra_nodes=2, media_count=1)
    r_put1 = client.put("/api/applets/loom/weaves/w_one", json={"title": "Harbor Study", "weave": w1})
    assert r_put1.status_code == 200
    s1 = r_put1.json()
    assert loom_db_path.is_file()
    assert s1["id"] == "w_one"
    assert s1["title"] == "Harbor Study"
    assert s1["node_count"] == 3
    assert s1["media_count"] == 1
    assert s1["created_at"] > 0
    assert s1["updated_at"] >= s1["created_at"]

    time.sleep(0.01)
    w2 = _sample_weave("w_two", title="Second Study", extra_nodes=0, media_count=0)
    r_put2 = client.put("/api/applets/loom/weaves/w_two", json={"weave": w2})
    assert r_put2.status_code == 200
    s2 = r_put2.json()
    assert s2["title"] == "Second Study"
    assert s2["node_count"] == 1
    assert s2["media_count"] == 0

    # List is ordered by updated_at DESC
    r_list = client.get("/api/applets/loom/weaves")
    assert r_list.status_code == 200
    weaves = r_list.json()["weaves"]
    assert [w["id"] for w in weaves] == ["w_two", "w_one"]

    # Update w_one preserves created_at and moves it to top of list
    time.sleep(0.01)
    w1_updated = _sample_weave("w_one", title="Harbor Study v2", extra_nodes=3, media_count=2)
    r_upd = client.put(
        "/api/applets/loom/weaves/w_one",
        json={"title": "Harbor Study v2", "weave": w1_updated},
    )
    assert r_upd.status_code == 200
    s1_upd = r_upd.json()
    assert s1_upd["created_at"] == s1["created_at"]
    assert s1_upd["updated_at"] > s1["updated_at"]
    assert s1_upd["node_count"] == 4
    assert s1_upd["media_count"] == 2

    r_list2 = client.get("/api/applets/loom/weaves")
    assert [w["id"] for w in r_list2.json()["weaves"]] == ["w_one", "w_two"]

    # Detail fetch returns full weave payload
    r_get = client.get("/api/applets/loom/weaves/w_one")
    assert r_get.status_code == 200
    detail = r_get.json()
    assert detail["id"] == "w_one"
    assert detail["title"] == "Harbor Study v2"
    assert detail["weave"]["rootId"] == "root_1"
    assert len(detail["weave"]["nodes"]) == 4

    # Storage summary reports filename only (no absolute path), byte count, and weave count
    summary = loom_api.get_loom_storage_summary()
    assert summary is not None
    assert summary["filename"] == "loom.db"
    assert summary["bytes"] > 0
    assert summary["weave_count"] == 2

    # Zero absolute paths in any API response
    abs_root = str(loom_db_path.parent.parent)
    for resp_text in (r_put1.text, r_list2.text, r_get.text, json.dumps(summary)):
        assert abs_root not in resp_text
        assert str(loom_db_path) not in resp_text

    # Delete removes row; second delete returns 404
    r_del = client.delete("/api/applets/loom/weaves/w_one")
    assert r_del.status_code == 200
    assert r_del.json() == {"deleted": True, "id": "w_one"}

    assert client.get("/api/applets/loom/weaves/w_one").status_code == 404
    assert client.delete("/api/applets/loom/weaves/w_one").status_code == 404

    summary_after = loom_api.get_loom_storage_summary()
    assert summary_after is not None
    assert summary_after["weave_count"] == 1


@pytest.mark.parametrize(
    "bad_id",
    [
        ".hidden",
        "bad..id",
        "has space",
        "bad$char",
        "a" * 129,
    ],
)
def test_invalid_weave_id_returns_400(loom_db_path: Path, bad_id: str):
    client = TestClient(app, base_url="http://127.0.0.1")

    assert client.get(f"/api/applets/loom/weaves/{bad_id}").status_code == 400
    assert client.put(
        f"/api/applets/loom/weaves/{bad_id}",
        json={"weave": _sample_weave()},
    ).status_code == 400
    assert client.delete(f"/api/applets/loom/weaves/{bad_id}").status_code == 400
    assert not loom_db_path.exists()


@pytest.mark.parametrize(
    "bad_weave",
    [
        {"rootId": "root_1"},  # missing nodes
        {"nodes": ["not", "a", "dict"], "rootId": "root_1"},
        {"nodes": {}},  # missing rootId
        {"nodes": {}, "rootId": ""},
        {"nodes": {}, "rootId": "   "},
        {"nodes": {}, "rootId": 123},
    ],
)
def test_invalid_weave_payload_returns_422(loom_db_path: Path, bad_weave: dict):
    client = TestClient(app, base_url="http://127.0.0.1")

    r = client.put("/api/applets/loom/weaves/w_valid", json={"weave": bad_weave})
    assert r.status_code == 422
    assert not loom_db_path.exists()


def test_oversized_payload_returns_413(loom_db_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(loom_api, "MAX_WEAVE_PAYLOAD_BYTES", 256)
    client = TestClient(app, base_url="http://127.0.0.1")

    big_weave = _sample_weave("w_big", extra_nodes=5)
    r = client.put("/api/applets/loom/weaves/w_big", json={"weave": big_weave})
    assert r.status_code == 413
    assert not loom_db_path.exists()


def test_uri_special_chars_in_db_path_and_title_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    special_dir = tmp_path / "dir#with?chars"
    db_file = special_dir / "loom.db"
    monkeypatch.setenv("HEYLOOK_LOOM_DB_PATH", str(db_file))
    client = TestClient(app, base_url="http://127.0.0.1")

    r_long = client.put(
        "/api/applets/loom/weaves/w_long",
        json={"title": "x" * 257, "weave": _sample_weave("w_long")},
    )
    assert r_long.status_code == 422

    r_put = client.put(
        "/api/applets/loom/weaves/w_uri",
        json={"title": "Special URI", "weave": _sample_weave("w_uri")},
    )
    assert r_put.status_code == 200
    r_get = client.get("/api/applets/loom/weaves/w_uri")
    assert r_get.status_code == 200
    assert r_get.json()["title"] == "Special URI"
    summary = loom_api.get_loom_storage_summary()
    assert summary is not None and summary["weave_count"] == 1


def test_loom_router_excluded_from_openapi_and_errors_propagate(
    loom_db_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sqlite3

    schema = app.openapi()
    assert not any(p.startswith("/api/applets/loom") for p in schema["paths"])

    # Create the DB file so _list_weaves_sync opens it, then simulate a lock error.
    loom_db_path.parent.mkdir(parents=True, exist_ok=True)
    loom_db_path.write_bytes(b"")

    def _locked(_path):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(loom_api, "_connect_ro", _locked)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        loom_api._list_weaves_sync()
