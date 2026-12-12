# tests/unit/test_preset_store.py
"""User preset storage contract for the DuckDB store.

Presets are named bundles of system_prompt + sampler params, authored from
the UI (distinct from the bundled TOML sampler registry in presets.py, which
is server-side and request-scoped via ``ChatRequest.preset``). Names are
unique, enforced in code -- the store's single serialized writer makes the
check race-free.

The route tests in test_preset_api.py call these same functions through a
thin pass-through (ValueError -> 400, None -> 404, PresetNameTaken -> 409), so
the partial update, unknown id, no-fields, delete, duplicate name, rename
collision and blank name cases live there. What stays here is what the routes
do not assert.
"""

import pytest
import pytest_asyncio

from heylook_llm import db


@pytest_asyncio.fixture
async def conn():
    connection = await db.get_connection(path=":memory:")
    yield connection
    await connection.close()


class TestPresetCrud:
    @pytest.mark.asyncio
    async def test_create_returns_full_preset(self, conn):
        p = await db.create_preset(
            conn, name="pirate", system_prompt="Talk like a pirate.",
            params={"temperature": 1.2, "top_p": 0.9},
        )
        assert p["name"] == "pirate"
        assert p["system_prompt"] == "Talk like a pirate."
        assert p["params"] == {"temperature": 1.2, "top_p": 0.9}
        assert p["id"] and p["created_at"] and p["updated_at"]

    @pytest.mark.asyncio
    async def test_params_round_trip_types(self, conn):
        params = {"temperature": 0.7, "top_k": 40, "enable_thinking": True, "seed": 0}
        p = await db.create_preset(conn, name="typed", params=params)
        got = await db.list_presets(conn)
        assert got[0]["params"] == params

    @pytest.mark.asyncio
    async def test_defaults_are_empty(self, conn):
        p = await db.create_preset(conn, name="bare")
        assert p["system_prompt"] is None
        assert p["params"] == {}

    @pytest.mark.asyncio
    async def test_list_ordered_by_name(self, conn):
        for name in ("zeta", "alpha", "mid"):
            await db.create_preset(conn, name=name)
        got = await db.list_presets(conn)
        assert [p["name"] for p in got] == ["alpha", "mid", "zeta"]

    @pytest.mark.asyncio
    async def test_update_fields(self, conn):
        p = await db.create_preset(conn, name="v1", system_prompt="old", params={"top_k": 1})
        updated = await db.update_preset(
            conn, p["id"], name="v2", system_prompt="new", params={"top_k": 2}
        )
        assert updated["name"] == "v2"
        assert updated["system_prompt"] == "new"
        assert updated["params"] == {"top_k": 2}
        assert updated["updated_at"] >= p["updated_at"]


class TestPresetNameUniqueness:
    @pytest.mark.asyncio
    async def test_update_keeping_own_name_is_fine(self, conn):
        p = await db.create_preset(conn, name="self")
        updated = await db.update_preset(conn, p["id"], name="self", system_prompt="x")
        assert updated["system_prompt"] == "x"

    @pytest.mark.asyncio
    async def test_rejected_create_does_not_wedge_connection(self, conn):
        await db.create_preset(conn, name="dup")
        with pytest.raises(db.PresetNameTaken):
            await db.create_preset(conn, name="dup")
        assert await db.create_preset(conn, name="fresh") is not None


class TestPresetValidation:
    @pytest.mark.asyncio
    async def test_params_must_be_a_dict(self, conn):
        with pytest.raises(ValueError):
            await db.create_preset(conn, name="bad", params=["not", "a", "dict"])

    @pytest.mark.asyncio
    async def test_unserializable_params_raise_value_error(self, conn):
        # json refuses a value it cannot represent (here a set) with TypeError;
        # the boundary must turn that into ValueError so the router 400s
        # instead of 500ing.
        with pytest.raises(ValueError):
            await db.create_preset(conn, name="bad", params={"seed": {1, 2}})


class TestPresetIsolation:
    @pytest.mark.asyncio
    async def test_clear_all_data_keeps_presets(self, conn):
        # Presets are configuration, not conversation data -- the danger-zone
        # clear must not take them.
        await db.create_preset(conn, name="survivor")
        await db.create_conversation(conn, title="doomed")
        await db.clear_all_data(conn)
        assert [p["name"] for p in await db.list_presets(conn)] == ["survivor"]

    @pytest.mark.asyncio
    async def test_presets_survive_schema_recreate(self, tmp_path, monkeypatch):
        # The fresh-start recreate on a _SCHEMA_VERSION mismatch drops the
        # data tables; presets are versionless config and must NOT be in the
        # drop list.
        path = tmp_path / "recreate.db"
        conn = await db.get_connection(path=path)
        await db.create_preset(conn, name="keeper")
        await db.create_conversation(conn, title="doomed")
        await conn.close()

        monkeypatch.setattr(db, "_SCHEMA_VERSION", db._SCHEMA_VERSION + 1)
        conn = await db.get_connection(path=path)
        try:
            assert await db.list_conversations(conn) == []  # recreate happened
            assert [p["name"] for p in await db.list_presets(conn)] == ["keeper"]
        finally:
            await conn.close()

    @pytest.mark.asyncio
    async def test_wal_allows_concurrent_reader_while_store_open(self, tmp_path):
        # The main operational win of SQLite WAL over DuckDB: a second process
        # or CLI connection can read concurrently while the server holds the DB.
        path = tmp_path / "wal.db"
        primary = await db.get_connection(path=path)
        try:
            await db.create_preset(primary, name="live", system_prompt="Hello")
            reader = await db.get_connection(path=path)
            try:
                got = await db.list_presets(reader)
                assert [p["name"] for p in got] == ["live"]
            finally:
                await reader.close()
        finally:
            await primary.close()


class TestPresetMetadataAndAdditiveColumns:
    @pytest.mark.asyncio
    async def test_external_key_prompt_mode_and_prompt_sha256(self, conn):
        p = await db.create_preset(
            conn,
            name="Editor",
            system_prompt="Line 1\r\nLine 2",
            external_key="writing/editor",
            seeded_sha256=db.compute_prompt_sha256("Line 1\nLine 2"),
            prompt_mode="prepend",
        )
        assert p["external_key"] == "writing/editor"
        assert p["prompt_mode"] == "prepend"
        assert p["prompt_sha256"] == db.compute_prompt_sha256("Line 1\nLine 2")
        assert p["seeded_sha256"] == p["prompt_sha256"]

        # Lookup by id and external_key both return the same preset.
        by_id = await db.get_preset(conn, p["id"])
        by_key = await db.get_preset(conn, "writing/editor")
        assert by_id == by_key == p
        assert await db.get_preset(conn, "does-not-exist") is None

        # get_preset_by_ref also resolves exact name.
        assert await db.get_preset_by_ref(conn, "Editor") == p

        # Duplicate external_key raises PresetExternalKeyTaken without wedging store.
        with pytest.raises(db.PresetExternalKeyTaken):
            await db.create_preset(conn, name="Other", external_key="writing/editor")
        other = await db.create_preset(conn, name="Other", external_key="writing/other")
        with pytest.raises(db.PresetExternalKeyTaken):
            await db.update_preset(conn, other["id"], external_key="writing/editor")

        # Invalid prompt_mode rejected.
        with pytest.raises(ValueError):
            await db.create_preset(conn, name="BadMode", prompt_mode="splice")

    @pytest.mark.asyncio
    async def test_legacy_presets_table_upgrades_additively_without_data_loss(self, tmp_path):
        import sqlite3

        db_path = tmp_path / "legacy.db"
        raw = sqlite3.connect(str(db_path))
        raw.executescript(
            """
            CREATE TABLE presets (
                id            TEXT PRIMARY KEY,
                name          TEXT NOT NULL,
                system_prompt TEXT,
                params        TEXT NOT NULL DEFAULT '{}',
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL
            );
            CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO schema_meta (key, value) VALUES ('version', '7');
            INSERT INTO presets (id, name, system_prompt, params, created_at, updated_at)
            VALUES ('legacy-1', 'Legacy', 'Keep me intact.', '{"temperature": 0.6}', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
            """
        )
        raw.commit()
        raw.close()

        store = await db.get_connection(path=db_path)
        try:
            got = await db.get_preset(store, "legacy-1")
            assert got is not None
            assert got["name"] == "Legacy"
            assert got["system_prompt"] == "Keep me intact."
            assert got["params"] == {"temperature": 0.6}
            assert got["external_key"] is None
            assert got["seeded_sha256"] is None
            assert got["prompt_mode"] == "replace"
            assert got["prompt_sha256"] == db.compute_prompt_sha256("Keep me intact.")

            # Now stamp external_key and verify unique index works on upgraded table.
            updated = await db.update_preset(
                store, "legacy-1", external_key="legacy/key", prompt_mode="append"
            )
            assert updated["external_key"] == "legacy/key"
            assert updated["prompt_mode"] == "append"
            assert (await db.get_preset(store, "legacy/key"))["id"] == "legacy-1"
        finally:
            await store.close()
