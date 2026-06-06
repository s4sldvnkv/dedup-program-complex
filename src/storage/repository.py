"""Repository layer: typed async CRUD for all ORM models."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from dedup.models import DeduplicationResult, FeedbackRequest, RecordWithGroup
from storage.models import DeduplicationRun, FeedbackORM, VulnerabilityRecordORM


# ── DeduplicationRun ──────────────────────────────────────────────────────────

async def create_run(
    session: AsyncSession,
    *,
    source: str = "api",
) -> DeduplicationRun:
    run = DeduplicationRun(id=str(uuid.uuid4()), source=source)
    session.add(run)
    await session.flush()
    return run


async def finish_run(
    session: AsyncSession,
    run: DeduplicationRun,
    result: DeduplicationResult,
) -> None:
    run.finished_at = datetime.now(timezone.utc)
    run.total_input = result.total_input
    run.total_unique = result.total_unique
    run.total_duplicates = result.total_duplicates
    run.needs_review_count = result.needs_review_count
    run.processing_time_seconds = result.processing_time_seconds
    await session.flush()


async def get_run(
    session: AsyncSession, run_id: str
) -> DeduplicationRun | None:
    return await session.get(DeduplicationRun, run_id)


async def list_runs(
    session: AsyncSession, *, limit: int = 50, offset: int = 0
) -> list[DeduplicationRun]:
    stmt = (
        select(DeduplicationRun)
        .order_by(DeduplicationRun.started_at.desc())
        .limit(limit)
        .offset(offset)
    )
    result = await session.execute(stmt)
    return list(result.scalars())


# ── VulnerabilityRecordORM ─────────────────────────────────────────────────────

async def save_records(
    session: AsyncSession,
    run_id: str,
    records: list[RecordWithGroup],
) -> list[VulnerabilityRecordORM]:
    """Persist all records from a deduplication run."""
    orm_records: list[VulnerabilityRecordORM] = []
    for rec in records:
        orm = VulnerabilityRecordORM(
            record_id=rec.record_id,
            run_id=run_id,
            name=rec.payload.name,
            severity=rec.payload.severity.value,
            template_id=rec.template_id,
            issue_type=rec.issue_type,
            timestamp=rec.timestamp,
            duplicate_group_id=rec.duplicate_group_id,
            is_base_record=rec.is_base_record,
            needs_review=rec.needs_review,
            ml_confidence=rec.ml_confidence,
            raw_record=rec.model_dump(mode="json"),
        )
        session.add(orm)
        orm_records.append(orm)
    await session.flush()
    return orm_records


async def get_record_by_id(
    session: AsyncSession, record_id: str
) -> VulnerabilityRecordORM | None:
    stmt = select(VulnerabilityRecordORM).where(
        VulnerabilityRecordORM.record_id == record_id
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def list_records_by_group(
    session: AsyncSession, group_id: str
) -> list[VulnerabilityRecordORM]:
    stmt = select(VulnerabilityRecordORM).where(
        VulnerabilityRecordORM.duplicate_group_id == group_id
    )
    result = await session.execute(stmt)
    return list(result.scalars())


# ── FeedbackORM ───────────────────────────────────────────────────────────────

async def save_feedback(
    session: AsyncSession,
    feedback: FeedbackRequest,
    operator: str,
) -> FeedbackORM:
    """Persist operator feedback and optionally link to the stored record."""
    # Try to find the corresponding VulnerabilityRecordORM
    vuln_record = await get_record_by_id(session, feedback.record_id)

    orm = FeedbackORM(
        record_id=feedback.record_id,
        vuln_record_pk=vuln_record.id if vuln_record else None,
        operator=operator,
        confirmed=feedback.confirmed,
        correct_group_id=feedback.correct_group_id,
        comment=feedback.comment,
    )
    session.add(orm)
    await session.flush()
    return orm


async def list_feedback(
    session: AsyncSession,
    *,
    record_id: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[FeedbackORM]:
    stmt = select(FeedbackORM).order_by(FeedbackORM.received_at.desc())
    if record_id:
        stmt = stmt.where(FeedbackORM.record_id == record_id)
    stmt = stmt.limit(limit).offset(offset)
    result = await session.execute(stmt)
    return list(result.scalars())


async def get_feedback_stats(
    session: AsyncSession,
) -> dict[str, Any]:
    """Return aggregate feedback counts for model retraining dashboard."""
    from sqlalchemy import func

    total_stmt = select(func.count()).select_from(FeedbackORM)
    confirmed_stmt = select(func.count()).select_from(FeedbackORM).where(
        FeedbackORM.confirmed.is_(True)
    )
    total = (await session.execute(total_stmt)).scalar_one()
    confirmed = (await session.execute(confirmed_stmt)).scalar_one()
    return {
        "total": total,
        "confirmed": confirmed,
        "rejected": total - confirmed,
    }
