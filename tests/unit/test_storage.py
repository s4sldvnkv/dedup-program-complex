"""Unit tests for storage layer using SQLite in-memory database."""

from __future__ import annotations

import os
import pytest
import pytest_asyncio

# Force SQLite in-memory for all storage tests
os.environ.setdefault("DEDUP_DATABASE_URL", "sqlite+aiosqlite://")


@pytest_asyncio.fixture(autouse=True)
async def fresh_db():
    """Reset engine and recreate tables before each test."""
    from storage.db import reset_engine, create_tables
    await reset_engine()
    await create_tables()
    yield
    await reset_engine()


# ── DeduplicationRun ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_and_get_run():
    from storage.db import get_session
    from storage.repository import create_run, get_run

    async with get_session() as session:
        run = await create_run(session, source="test")
        run_id = run.id
        await session.commit()

    async with get_session() as session:
        fetched = await get_run(session, run_id)
        assert fetched is not None
        assert fetched.source == "test"


@pytest.mark.asyncio
async def test_finish_run_updates_stats():
    from storage.db import get_session
    from storage.repository import create_run, finish_run, get_run
    from dedup.models import DeduplicationResult

    result = DeduplicationResult(
        total_input=5,
        total_unique=4,
        total_duplicates=1,
        needs_review_count=0,
        processing_time_seconds=0.05,
    )

    async with get_session() as session:
        run = await create_run(session, source="test")
        await finish_run(session, run, result)
        run_id = run.id
        await session.commit()

    async with get_session() as session:
        fetched = await get_run(session, run_id)
        assert fetched.total_input == 5
        assert fetched.total_duplicates == 1
        assert fetched.processing_time_seconds == pytest.approx(0.05)


@pytest.mark.asyncio
async def test_list_runs():
    from storage.db import get_session
    from storage.repository import create_run, list_runs

    async with get_session() as session:
        for i in range(3):
            await create_run(session, source=f"source-{i}")
        await session.commit()

    async with get_session() as session:
        runs = await list_runs(session)
        assert len(runs) == 3


# ── VulnerabilityRecord ────────────────────────────────────────────────────────

def _make_record_with_group(record_id: str, group_id: str | None = None) -> "RecordWithGroup":
    from dedup.models import RecordWithGroup
    return RecordWithGroup.model_validate({
        "record_id": record_id,
        "payload": {"name": "SQL Injection", "description": "desc"},
        "template_id": "sqli-001",
        "duplicate_group_id": group_id,
        "is_base_record": group_id is not None,
        "needs_review": False,
    })


@pytest.mark.asyncio
async def test_save_and_get_records():
    from storage.db import get_session
    from storage.repository import create_run, save_records, get_record_by_id

    records = [
        _make_record_with_group("rec-aaa", "group-1"),
        _make_record_with_group("rec-bbb", "group-1"),
        _make_record_with_group("rec-ccc", None),
    ]

    async with get_session() as session:
        run = await create_run(session, source="test")
        await save_records(session, run.id, records)
        await session.commit()

    async with get_session() as session:
        rec = await get_record_by_id(session, "rec-aaa")
        assert rec is not None
        assert rec.duplicate_group_id == "group-1"
        assert rec.is_base_record is True


@pytest.mark.asyncio
async def test_list_records_by_group():
    from storage.db import get_session
    from storage.repository import create_run, save_records, list_records_by_group

    records = [
        _make_record_with_group("r1", "grp-x"),
        _make_record_with_group("r2", "grp-x"),
        _make_record_with_group("r3", "grp-y"),
    ]

    async with get_session() as session:
        run = await create_run(session)
        await save_records(session, run.id, records)
        await session.commit()

    async with get_session() as session:
        group_records = await list_records_by_group(session, "grp-x")
        assert len(group_records) == 2


@pytest.mark.asyncio
async def test_get_nonexistent_record_returns_none():
    from storage.db import get_session
    from storage.repository import get_record_by_id

    async with get_session() as session:
        result = await get_record_by_id(session, "nonexistent-id")
        assert result is None


# ── Feedback ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_save_and_list_feedback():
    from storage.db import get_session
    from storage.repository import save_feedback, list_feedback
    from dedup.models import FeedbackRequest

    fb = FeedbackRequest(
        record_id="rec-aaa",
        confirmed=True,
        comment="Confirmed duplicate",
    )

    async with get_session() as session:
        await save_feedback(session, fb, "analyst-1")
        await session.commit()

    async with get_session() as session:
        rows = await list_feedback(session)
        assert len(rows) == 1
        assert rows[0].confirmed is True
        assert rows[0].operator == "analyst-1"


@pytest.mark.asyncio
async def test_filter_feedback_by_record_id():
    from storage.db import get_session
    from storage.repository import save_feedback, list_feedback
    from dedup.models import FeedbackRequest

    async with get_session() as session:
        await save_feedback(session, FeedbackRequest(record_id="r1", confirmed=True), "op")
        await save_feedback(session, FeedbackRequest(record_id="r2", confirmed=False), "op")
        await session.commit()

    async with get_session() as session:
        rows = await list_feedback(session, record_id="r1")
        assert len(rows) == 1
        assert rows[0].record_id == "r1"


@pytest.mark.asyncio
async def test_feedback_stats():
    from storage.db import get_session
    from storage.repository import save_feedback, get_feedback_stats
    from dedup.models import FeedbackRequest

    async with get_session() as session:
        await save_feedback(session, FeedbackRequest(record_id="r1", confirmed=True), "op")
        await save_feedback(session, FeedbackRequest(record_id="r2", confirmed=True), "op")
        await save_feedback(session, FeedbackRequest(record_id="r3", confirmed=False), "op")
        await session.commit()

    async with get_session() as session:
        stats = await get_feedback_stats(session)
        assert stats["total"] == 3
        assert stats["confirmed"] == 2
        assert stats["rejected"] == 1
