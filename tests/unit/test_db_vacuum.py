"""Unit tests for periodic startup maintenance: SQLite VACUUM and JS security reminder."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from heylook_llm.db import (
    append_message,
    create_conversation,
    delete_conversation,
    get_connection,
)
from heylook_llm.storage_api import check_js_security_watch_reminder


@pytest.mark.unit
class TestStoreMaybeVacuum:
    @pytest.mark.asyncio
    async def test_disabled_when_interval_is_zero(self, tmp_path):
        db = await get_connection(tmp_path / "test.db")
        try:
            res = await db.maybe_vacuum(0)
            assert res["ran"] is False
            assert res["reason"] == "disabled"
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_skipped_for_memory_db(self):
        db = await get_connection(":memory:")
        try:
            res = await db.maybe_vacuum(7)
            assert res["ran"] is False
            assert res["reason"] == "memory_db"
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_fresh_db_with_zero_freelist_stamps_timestamp_without_rewrite(self, tmp_path):
        db = await get_connection(tmp_path / "fresh.db")
        t0 = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
        try:
            res = await db.maybe_vacuum(7, now=t0)
            assert res["ran"] is False
            assert res["reason"] == "no_freelist"
            assert res["freelist_before"] == 0
            assert res["last_vacuum_at"] == t0.isoformat()

            # Immediate re-check within interval returns not_due.
            res2 = await db.maybe_vacuum(7, now=t0 + timedelta(days=2))
            assert res2["ran"] is False
            assert res2["reason"] == "not_due"
        finally:
            await db.close()

    @pytest.mark.asyncio
    async def test_vacuums_freelist_pages_shrinks_file_and_respects_interval(self, tmp_path):
        db_path = tmp_path / "bloated.db"
        db = await get_connection(db_path)
        t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
        try:
            # Create substantial payload and delete it so SQLite accumulates freelist pages.
            payload = "x" * 200_000
            for idx in range(5):
                conv = await create_conversation(db, title=f"c{idx}")
                await append_message(db, conv["id"], role="user", content=payload)
                await delete_conversation(db, conv["id"])
            await db.checkpoint_wal()

            res = await db.maybe_vacuum(7, now=t0)
            assert res["ran"] is True
            assert res["reason"] == "vacuumed"
            assert res["freelist_before"] > 0
            assert res["bytes_after"] < res["bytes_before"]
            assert res["reclaimed_bytes"] > 0
            assert res["last_vacuum_at"] == t0.isoformat()

            # Verify freelist is now 0.
            freelist_after = await db.run(
                lambda conn: conn.execute("PRAGMA freelist_count").fetchone()[0],
                readonly=True,
            )
            assert freelist_after == 0

            # Even if new freelist pages appear within the interval, it stays not_due.
            conv = await create_conversation(db, title="recent")
            await append_message(db, conv["id"], role="user", content=payload)
            await delete_conversation(db, conv["id"])
            await db.checkpoint_wal()

            res_early = await db.maybe_vacuum(7, now=t0 + timedelta(days=3))
            assert res_early["ran"] is False
            assert res_early["reason"] == "not_due"

            # Once interval elapses, vacuum runs again.
            res_due = await db.maybe_vacuum(7, now=t0 + timedelta(days=8))
            assert res_due["ran"] is True
            assert res_due["reason"] == "vacuumed"
            assert res_due["freelist_before"] > 0
        finally:
            await db.close()


@pytest.mark.unit
class TestJsSecurityWatchReminder:
    def test_disabled_when_interval_zero(self, tmp_path):
        assert check_js_security_watch_reminder(0, state_dir=tmp_path) is None

    def test_missing_report_returns_reminder(self, tmp_path):
        msg = check_js_security_watch_reminder(7, state_dir=tmp_path)
        assert msg is not None
        assert "js_security_watch.py run" in msg
        assert "no recorded run" in msg

    def test_recent_report_returns_none(self, tmp_path):
        t0 = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
        (tmp_path / "latest_report.json").write_text(
            json.dumps({"checked_at": (t0 - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")}),
            encoding="utf-8",
        )
        assert check_js_security_watch_reminder(7, state_dir=tmp_path, now=t0) is None

    def test_stale_report_returns_age_reminder(self, tmp_path):
        t0 = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
        (tmp_path / "latest_report.json").write_text(
            json.dumps({"checked_at": (t0 - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")}),
            encoding="utf-8",
        )
        msg = check_js_security_watch_reminder(7, state_dir=tmp_path, now=t0)
        assert msg is not None
        assert "10d ago" in msg
        assert "threshold 7d" in msg
        assert "js_security_watch.py run" in msg
