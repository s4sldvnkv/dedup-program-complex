"""POST /deduplicate endpoint."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ValidationError

from api.auth import TokenPayload, get_current_user
from api.deps import get_pipeline
from dedup.models import DeduplicationResult, VulnerabilityRecord
from dedup.pipeline import DeduplicationPipeline

logger = logging.getLogger(__name__)

router = APIRouter()


class DeduplicateRequest(BaseModel):
    records: list[dict[str, Any]]


@router.post(
    "/deduplicate",
    response_model=DeduplicationResult,
    tags=["deduplication"],
    summary="Deduplicate a batch of vulnerability records",
)
async def deduplicate(
    body: DeduplicateRequest,
    pipeline: DeduplicationPipeline = Depends(get_pipeline),
    user: TokenPayload = Depends(get_current_user),
) -> DeduplicationResult:
    """Accept a JSON array of vulnerability records, return deduplicated results.

    Records that fail Pydantic validation are placed in the quarantine list
    and do **not** stop processing of the remaining records.
    Results are persisted to the database when storage is available.
    """
    if not body.records:
        raise HTTPException(status_code=422, detail="records list must not be empty")

    valid: list[VulnerabilityRecord] = []
    quarantine: list[dict[str, Any]] = []

    for raw in body.records:
        try:
            valid.append(VulnerabilityRecord.model_validate(raw))
        except (ValidationError, Exception) as exc:
            quarantine.append({"raw": raw, "error": str(exc)})
            logger.warning("Quarantined record: %s", exc)

    result = pipeline.run(valid, quarantine=quarantine)

    # Persist to DB (best-effort — never fails the request)
    await _persist_result(result, source="api")

    return result


async def _persist_result(result: DeduplicationResult, source: str) -> None:
    try:
        from storage import create_run, finish_run, get_session, save_records

        async with get_session() as session:
            run = await create_run(session, source=source)
            await save_records(session, run.id, result.records)
            await finish_run(session, run, result)
            await session.commit()
    except Exception as exc:
        logger.warning("DB persistence failed (non-fatal): %s", exc)
