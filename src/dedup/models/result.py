"""Output schema: deduplication results and feedback."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from .record import VulnerabilityRecord


class RecordWithGroup(VulnerabilityRecord):
    """VulnerabilityRecord enriched with deduplication output fields."""

    duplicate_group_id: str | None = Field(
        default=None,
        description="UUID of the duplicate group; null if record is unique",
    )
    is_base_record: bool = Field(
        default=False,
        description="True for the earliest-timestamp record in a duplicate group",
    )
    needs_review: bool = Field(
        default=False,
        description="True when ML confidence is below ml_threshold",
    )
    ml_confidence: float | None = Field(
        default=None,
        description="Classifier probability score [0, 1]",
    )


class DeduplicationResult(BaseModel):
    """Complete output of one deduplication run."""

    records: list[RecordWithGroup] = Field(default_factory=list)
    total_input: int = Field(default=0)
    total_unique: int = Field(default=0)
    total_duplicates: int = Field(default=0)
    needs_review_count: int = Field(default=0)
    processing_time_seconds: float | None = None
    quarantine: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Records that failed validation",
    )


class FeedbackRequest(BaseModel):
    """Operator feedback on a deduplication decision."""

    record_id: str = Field(..., description="UUID of the record being reviewed")
    confirmed: bool = Field(
        ..., description="True = duplicate confirmed, False = not a duplicate"
    )
    correct_group_id: str | None = Field(
        default=None,
        description="Correct duplicate_group_id if operator overrides the assignment",
    )
    comment: str = Field(default="", description="Free-text operator note")


class FeedbackResponse(BaseModel):
    """Acknowledgement returned after feedback is stored."""

    record_id: str
    accepted: bool
    message: str = ""
