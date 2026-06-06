"""GET /metrics and GET /runs endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query

from api.auth import TokenPayload, get_current_user

logger = logging.getLogger(__name__)

router = APIRouter(tags=["metrics"])


@router.get("/metrics", summary="Aggregated deduplication and feedback metrics")
async def get_metrics(
    _user: TokenPayload = Depends(get_current_user),
) -> dict:
    """Return aggregated metrics from all stored deduplication runs.

    Computes:
    - Total runs, total records processed
    - Average deduplication ratio (DR)
    - Feedback stats (confirmed / rejected / EAR)
    Falls back to zeros when storage is unavailable.
    """
    try:
        from sqlalchemy import func, select
        from storage.db import get_session
        from storage.models import DeduplicationRun, FeedbackORM
        from dedup.metrics import (
            compute_deduplication_ratio,
            compute_expert_agreement_rate,
        )

        async with get_session() as session:
            # Run stats
            run_stmt = select(
                func.count(DeduplicationRun.id).label("total_runs"),
                func.sum(DeduplicationRun.total_input).label("total_input"),
                func.sum(DeduplicationRun.total_unique).label("total_unique"),
                func.sum(DeduplicationRun.total_duplicates).label("total_duplicates"),
                func.sum(DeduplicationRun.needs_review_count).label("needs_review"),
                func.avg(DeduplicationRun.processing_time_seconds).label("avg_time"),
            )
            run_row = (await session.execute(run_stmt)).one()

            # Feedback stats
            fb_total = (
                await session.execute(select(func.count(FeedbackORM.id)))
            ).scalar_one()
            fb_confirmed = (
                await session.execute(
                    select(func.count(FeedbackORM.id)).where(
                        FeedbackORM.confirmed.is_(True)
                    )
                )
            ).scalar_one()

        total_input = int(run_row.total_input or 0)
        total_unique = int(run_row.total_unique or 0)
        dr = compute_deduplication_ratio(total_input, total_unique)
        ear = compute_expert_agreement_rate(fb_confirmed, fb_total)

        return {
            "total_runs": int(run_row.total_runs or 0),
            "total_input": total_input,
            "total_unique": total_unique,
            "total_duplicates": int(run_row.total_duplicates or 0),
            "needs_review_total": int(run_row.needs_review or 0),
            "avg_processing_time_seconds": round(float(run_row.avg_time or 0), 4),
            "deduplication_ratio": round(dr, 4),
            "feedback": {
                "total": fb_total,
                "confirmed": fb_confirmed,
                "rejected": fb_total - fb_confirmed,
                "expert_agreement_rate": round(ear, 4),
            },
        }
    except Exception as exc:
        logger.warning("Metrics query failed (non-fatal): %s", exc)
        return {
            "total_runs": 0,
            "total_input": 0,
            "total_unique": 0,
            "total_duplicates": 0,
            "needs_review_total": 0,
            "avg_processing_time_seconds": 0.0,
            "deduplication_ratio": 0.0,
            "feedback": {
                "total": 0,
                "confirmed": 0,
                "rejected": 0,
                "expert_agreement_rate": 0.0,
            },
        }


@router.get("/runs", summary="List deduplication run history")
async def list_runs(
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _user: TokenPayload = Depends(get_current_user),
) -> list[dict]:
    """Return a paginated list of past deduplication runs."""
    try:
        from storage import get_session, list_runs as db_list_runs

        async with get_session() as session:
            runs = await db_list_runs(session, limit=limit, offset=offset)
            return [
                {
                    "id": r.id,
                    "started_at": r.started_at.isoformat(),
                    "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                    "total_input": r.total_input,
                    "total_unique": r.total_unique,
                    "total_duplicates": r.total_duplicates,
                    "needs_review_count": r.needs_review_count,
                    "processing_time_seconds": r.processing_time_seconds,
                    "source": r.source,
                }
                for r in runs
            ]
    except Exception as exc:
        logger.warning("Runs query failed (non-fatal): %s", exc)
        return []
