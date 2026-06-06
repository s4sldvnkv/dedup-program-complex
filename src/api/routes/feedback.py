"""POST /feedback endpoint."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from api.auth import TokenPayload, get_current_user
from dedup.models import FeedbackRequest, FeedbackResponse

logger = logging.getLogger(__name__)

router = APIRouter()


class FeedbackEntry(BaseModel):
    feedback: FeedbackRequest
    received_at: datetime
    operator: str


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    tags=["feedback"],
    summary="Submit operator feedback on a deduplication decision",
)
async def submit_feedback(
    body: FeedbackRequest,
    user: TokenPayload = Depends(get_current_user),
) -> FeedbackResponse:
    """Store operator feedback for later model retraining.

    - ``confirmed=true`` means the duplicate decision was correct.
    - ``confirmed=false`` means it was wrong; ``correct_group_id`` can specify
      the right group (or ``null`` to mark the record as unique).

    Feedback is persisted to the database when storage is available.
    """
    logger.info(
        "Feedback received: record_id=%s confirmed=%s operator=%s",
        body.record_id, body.confirmed, user.sub,
    )
    await _persist_feedback(body, user.sub)
    return FeedbackResponse(
        record_id=body.record_id,
        accepted=True,
        message="Feedback recorded.",
    )


@router.get(
    "/feedback",
    tags=["feedback"],
    summary="List stored feedback entries",
)
async def list_feedback(
    record_id: str | None = None,
    limit: int = 100,
    offset: int = 0,
    _user: TokenPayload = Depends(get_current_user),
) -> list[dict]:
    """Return feedback entries from the database.

    Optionally filter by ``record_id``.
    Falls back to an empty list when storage is unavailable.
    """
    try:
        from storage import list_feedback as db_list, get_session

        async with get_session() as session:
            rows = await db_list(
                session, record_id=record_id, limit=limit, offset=offset
            )
            return [
                {
                    "id": r.id,
                    "record_id": r.record_id,
                    "operator": r.operator,
                    "confirmed": r.confirmed,
                    "correct_group_id": r.correct_group_id,
                    "comment": r.comment,
                    "received_at": r.received_at.isoformat(),
                }
                for r in rows
            ]
    except Exception as exc:
        logger.warning("DB list_feedback failed (non-fatal): %s", exc)
        return []


async def _persist_feedback(body: FeedbackRequest, operator: str) -> None:
    try:
        from storage import get_session, save_feedback

        async with get_session() as session:
            await save_feedback(session, body, operator)
            await session.commit()
    except Exception as exc:
        logger.warning("DB save_feedback failed (non-fatal): %s", exc)
