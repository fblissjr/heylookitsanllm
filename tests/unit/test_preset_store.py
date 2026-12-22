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
        await db.create_preset(conn, name="typed", params=params)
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
    async def test_legacy_presets_table_recreates_cleanly_on_user_version_mismatch(self, tmp_path):
        import sqlite3

        db_path = tmp_path / "legacy.db"
        raw = sqlite3.connect(str(db_path))
        raw.executescript(
            """
            PRAGMA user_version = 7;
            CREATE TABLE presets (
                id            TEXT PRIMARY KEY,
                name          TEXT NOT NULL,
                system_prompt TEXT,
                params        TEXT NOT NULL DEFAULT '{}',
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL
            );
            INSERT INTO presets (id, name, system_prompt, params, created_at, updated_at)
            VALUES ('legacy-1', 'Legacy', 'Old schema row.', '{"temperature": 0.6}', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
            """
        )
        raw.commit()
        raw.close()

        store = await db.get_connection(path=db_path)
        try:
            ver = await store.run(lambda c: c.execute("PRAGMA user_version").fetchone()[0], readonly=True)
            assert ver == db._SCHEMA_VERSION
            # Legacy presets table missing canonical columns is recreated cleanly (no ALTER TABLE migrations).
            assert await db.list_presets(store) == []

            created = await db.create_preset(
                store,
                name="Fresh",
                system_prompt="Clean v8 row.",
                external_key="fresh/key",
                prompt_mode="append",
            )
            assert created["external_key"] == "fresh/key"
            assert created["prompt_mode"] == "append"
            assert (await db.get_preset(store, "fresh/key"))["id"] == created["id"]
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_v8_presets_survive_v9_recreate_with_description_and_reset_kind(self, tmp_path):
        import sqlite3

        db_path = tmp_path / "v8.db"
        raw = sqlite3.connect(str(db_path))
        raw.executescript(
            """
            PRAGMA user_version = 8;
            CREATE TABLE presets (
                id            TEXT PRIMARY KEY,
                name          TEXT NOT NULL,
                system_prompt TEXT,
                params        TEXT NOT NULL DEFAULT '{}',
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL,
                external_key  TEXT,
                seeded_sha256 TEXT,
                prompt_mode   TEXT NOT NULL DEFAULT 'replace',
                system_media  TEXT NOT NULL DEFAULT '[]',
                composition   TEXT,
                tags          TEXT NOT NULL DEFAULT '[]'
            );
            INSERT INTO presets (id, name, system_prompt, params, created_at, updated_at, external_key, tags)
            VALUES ('v8-1', 'KeptV8', 'Saved prompt.', '{"temperature": 0.9}', '2026-12-01T00:00:00+00:00', '2026-12-01T00:00:00+00:00', 'user:kept', '["creative"]');
            """
        )
        raw.commit()
        raw.close()

        store = await db.get_connection(path=db_path)
        try:
            ver = await store.run(lambda c: c.execute("PRAGMA user_version").fetchone()[0], readonly=True)
            assert ver == db._SCHEMA_VERSION == 9
            rows = await db.list_presets(store)
            assert len(rows) == 1
            assert rows[0]["name"] == "KeptV8"
            assert rows[0]["system_prompt"] == "Saved prompt."
            assert rows[0]["params"] == {"temperature": 0.9}
            assert rows[0]["description"] is None

            updated = await db.update_preset(store, "v8-1", description="  Updated desc.  ")
            assert updated["description"] == "Updated desc."
            cleared = await db.update_preset(store, "v8-1", description="")
            assert cleared["description"] is None

            reset_preset = await db.create_preset(
                store,
                name="ResetAll",
                description="Back to model defaults",
                tags=["default", "reset"],
                params={},
            )
            assert reset_preset["kind"] == "sampler"
            assert reset_preset["description"] == "Back to model defaults"
        finally:
            await store.close()


class TestStarterPresetSeeding:
    @pytest.mark.asyncio
    async def test_only_creating_the_default_store_seeds(self, tmp_path, monkeypatch):
        """Seeded once, at creation: a deleted starter preset must stay deleted."""
        from heylook_llm.data.presets import bundled_presets_dir
        from heylook_llm.preset_io import load_presets_from_paths

        async def names(path=None):
            store = await db.get_connection(path=path)
            try:
                return {p["name"]: p["id"] for p in await db.list_presets(store)}
            finally:
                await store.close()

        monkeypatch.setenv("HEYLOOK_DB_PATH", str(tmp_path / "default.db"))
        bundled = {r.name for r in load_presets_from_paths([bundled_presets_dir()])}
        seeded = await names()
        assert bundled and set(seeded) == bundled

        store = await db.get_connection()
        for preset_id in seeded.values():
            await db.delete_preset(store, preset_id)
        await store.close()
        assert await names() == {}

        assert await names(tmp_path / "explicit.db") == {}
