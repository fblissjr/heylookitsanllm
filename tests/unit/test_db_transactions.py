"""Tests for SQLite Store transaction recovery and atomic schema rebuilds."""
from __future__ import annotations

import sqlite3

import pytest

from heylook_llm import db


class _FailingCommitConn:
    """Proxy around a real sqlite3.Connection that fails COMMIT once."""

    def __init__(self, real: sqlite3.Connection, *, fail_commits: int = 1):
        self._real = real
        self._fail_commits = fail_commits

    @property
    def in_transaction(self) -> bool:
        return self._real.in_transaction

    def execute(self, sql: str, *args, **kwargs):
        if sql.strip().upper() == "COMMIT" and self._fail_commits > 0:
            self._fail_commits -= 1
            raise sqlite3.OperationalError("database is locked (simulated COMMIT failure)")
        return self._real.execute(sql, *args, **kwargs)

    def close(self):
        return self._real.close()


@pytest.mark.asyncio
async def test_store_run_failed_commit_rolls_back_and_does_not_wedge(tmp_path):
    store = db.Store(str(tmp_path / "conv.db"))
    try:
        real_conn = store._conn
        store._conn = _FailingCommitConn(real_conn, fail_commits=1)

        with pytest.raises(sqlite3.OperationalError, match="simulated COMMIT failure"):
            await store.run(
                lambda c: c.execute(
                    "INSERT INTO schema_meta (key, value) VALUES ('probe', '1')"
                )
            )

        assert real_conn.in_transaction is False

        # Subsequent Store.run must succeed rather than failing with
        # "cannot start a transaction within a transaction".
        val = await store.run(
            lambda c: c.execute(
                "SELECT value FROM schema_meta WHERE key = 'probe'"
            ).fetchone(),
            readonly=True,
        )
        assert val is None

        await store.run(
            lambda c: c.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('probe', 'ok')"
            )
        )
        row = await store.run(
            lambda c: c.execute(
                "SELECT value FROM schema_meta WHERE key = 'probe'"
            ).fetchone(),
            readonly=True,
        )
        assert row == ("ok",)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_store_run_heals_leftover_open_transaction(tmp_path, caplog):
    store = db.Store(str(tmp_path / "conv.db"))
    try:
        # Artificially leave a transaction open on the shared connection.
        store._conn.execute("BEGIN IMMEDIATE")
        assert store._conn.in_transaction is True

        with caplog.at_level("WARNING"):
            row = await store.run(
                lambda c: c.execute(
                    "SELECT value FROM schema_meta WHERE key = 'version'"
                ).fetchone(),
                readonly=True,
            )

        assert row is not None
        assert store._conn.in_transaction is False
        assert "leftover open transaction" in caplog.text
    finally:
        await store.close()


def test_store_init_schema_rebuild_rolls_back_on_error(tmp_path, monkeypatch):
    db_file = tmp_path / "rebuild.db"
    s1 = db.Store(str(db_file))
    # Downgrade schema version to trigger the destructive rebuild path on next init.
    s1._conn.execute("UPDATE schema_meta SET value = '1' WHERE key = 'version'")
    s1._conn.execute(
        "INSERT INTO conversations (id, title, created_at, updated_at) "
        "VALUES ('c1', 'keep-on-rollback', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
    )
    s1._conn.close()
    s1._executor.shutdown(wait=True)

    def _boom(self):
        raise RuntimeError("simulated mid-rebuild crash")

    monkeypatch.setattr(db.Store, "_ensure_preset_columns", _boom)
    with pytest.raises(RuntimeError, match="simulated mid-rebuild crash"):
        db.Store(str(db_file))

    # Because Store.__init__ wrapped the rebuild in BEGIN IMMEDIATE ... COMMIT,
    # the dropped table and version update were rolled back atomically.
    check = sqlite3.connect(str(db_file))
    try:
        ver = check.execute(
            "SELECT value FROM schema_meta WHERE key = 'version'"
        ).fetchone()
        conv = check.execute(
            "SELECT title FROM conversations WHERE id = 'c1'"
        ).fetchone()
        assert ver == ("1",)
        assert conv == ("keep-on-rollback",)
    finally:
        check.close()
