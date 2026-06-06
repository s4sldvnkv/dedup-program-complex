"""SQLAlchemy ORM models for the deduplication complex."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from storage.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


# Use JSONB on PostgreSQL, JSON elsewhere (SQLite in tests)
_JSON = JSON().with_variant(JSONB(), "postgresql")


class DeduplicationRun(Base):
    """Represents one invocation of the deduplication pipeline."""

    __tablename__ = "deduplication_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    total_input: Mapped[int] = mapped_column(Integer, default=0)
    total_unique: Mapped[int] = mapped_column(Integer, default=0)
    total_duplicates: Mapped[int] = mapped_column(Integer, default=0)
    needs_review_count: Mapped[int] = mapped_column(Integer, default=0)
    processing_time_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(
        String(32), default="api", comment="api | cli | kafka | webhook"
    )

    records: Mapped[list["VulnerabilityRecordORM"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class VulnerabilityRecordORM(Base):
    """Persisted vulnerability record with deduplication result fields."""

    __tablename__ = "vulnerability_records"
    __table_args__ = (
        Index("ix_vr_run_id", "run_id"),
        Index("ix_vr_group_id", "duplicate_group_id"),
        Index("ix_vr_record_id", "record_id", unique=True),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    record_id: Mapped[str] = mapped_column(String(36), nullable=False)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("deduplication_runs.id"), nullable=False
    )

    # Core payload fields (denormalised for query performance)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    template_id: Mapped[str] = mapped_column(String(128), default="")
    issue_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    # Dedup output fields
    duplicate_group_id: Mapped[str | None] = mapped_column(
        String(36), nullable=True
    )
    is_base_record: Mapped[bool] = mapped_column(Boolean, default=False)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)
    ml_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Full record stored as JSON for round-trip retrieval
    raw_record: Mapped[dict] = mapped_column(_JSON, nullable=False, default=dict)

    run: Mapped["DeduplicationRun"] = relationship(back_populates="records")
    feedback: Mapped[list["FeedbackORM"]] = relationship(
        back_populates="record", cascade="all, delete-orphan"
    )


class FeedbackORM(Base):
    """Operator feedback on a deduplication decision."""

    __tablename__ = "feedback"
    __table_args__ = (Index("ix_feedback_record_id", "record_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    record_id: Mapped[str] = mapped_column(String(36), nullable=False)
    vuln_record_pk: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("vulnerability_records.id"), nullable=True
    )
    operator: Mapped[str] = mapped_column(String(128), nullable=False)
    confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    correct_group_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    comment: Mapped[str] = mapped_column(Text, default="")
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow
    )

    record: Mapped["VulnerabilityRecordORM | None"] = relationship(
        back_populates="feedback"
    )
