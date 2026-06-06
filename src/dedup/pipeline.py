"""DeduplicationPipeline — orchestrates IR → features → ML → graph steps."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from dedup.features import extract
from dedup.graph import GroupBuilder
from dedup.ir import IRFilter
from dedup.ml import DuplicateClassifier
from dedup.models import (
    DeduplicationResult,
    RecordWithGroup,
    VulnerabilityRecord,
)

logger = logging.getLogger(__name__)


class DeduplicationPipeline:
    """End-to-end deduplication pipeline.

    Usage::

        pipeline = DeduplicationPipeline.from_config(cfg)
        result = pipeline.run(records)
    """

    def __init__(
        self,
        ir_threshold: float = 0.75,
        ml_threshold: float = 0.85,
        model_path: Path | str | None = None,
        ir_min_df: int = 1,
        ir_max_df: float = 0.95,
    ) -> None:
        self.ir_filter = IRFilter(
            ir_threshold=ir_threshold,
            min_df=ir_min_df,
            max_df=ir_max_df,
        )
        self.classifier = DuplicateClassifier(
            ml_threshold=ml_threshold,
            model_path=model_path,
        )
        self.group_builder = GroupBuilder()

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "DeduplicationPipeline":
        dedup_cfg = cfg.get("deduplication", {})
        return cls(
            ir_threshold=dedup_cfg.get("ir_threshold", 0.75),
            ml_threshold=dedup_cfg.get("ml_threshold", 0.85),
            model_path=dedup_cfg.get("model_path"),
            ir_min_df=dedup_cfg.get("ir_min_df", 1),
            ir_max_df=dedup_cfg.get("ir_max_df", 0.95),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        records: list[VulnerabilityRecord],
        quarantine: list[dict[str, Any]] | None = None,
    ) -> DeduplicationResult:
        """Deduplicate *records* and return a :class:`DeduplicationResult`."""
        t0 = time.monotonic()
        if quarantine is None:
            quarantine = []

        if not records:
            return DeduplicationResult(
                records=[],
                total_input=0,
                total_unique=0,
                total_duplicates=0,
                needs_review_count=0,
                processing_time_seconds=0.0,
                quarantine=quarantine,
            )

        # Step 1 — IR: fit TF-IDF, get candidate pairs
        logger.debug("IR step: vectorising %d records", len(records))
        self.ir_filter.fit_transform(records)
        candidates = self.ir_filter.candidate_pairs()
        logger.debug("IR step: %d candidate pairs above threshold", len(candidates))

        # Step 2 — ML: classify each candidate pair
        duplicate_edges: list[tuple[int, int]] = []
        needs_review_pairs: set[tuple[int, int]] = set()

        for i, j, cosine_score in candidates:
            feat = extract(records[i], records[j], cosine_score)
            is_dup, confidence = self.classifier.is_duplicate(feat)
            if is_dup:
                duplicate_edges.append((i, j))
            elif confidence > (self.classifier.ml_threshold * 0.7):
                # Borderline — flag both records for review
                needs_review_pairs.add((i, j))
                duplicate_edges.append((i, j))  # treat as dup but flag

        logger.debug("ML step: %d duplicate edges", len(duplicate_edges))

        # Step 3 — Graph grouping
        group_map = self.group_builder.build(records, duplicate_edges)
        base_indices = self.group_builder.base_records(records, group_map)

        # Step 4 — Build output records
        needs_review_indices: set[int] = set()
        for i, j in needs_review_pairs:
            needs_review_indices.add(i)
            needs_review_indices.add(j)

        output: list[RecordWithGroup] = []
        for idx, rec in enumerate(records):
            group_id = group_map[idx]
            output.append(
                RecordWithGroup(
                    **rec.model_dump(by_alias=False),
                    duplicate_group_id=group_id,
                    is_base_record=(idx in base_indices),
                    needs_review=(idx in needs_review_indices),
                )
            )

        # Compute stats
        grouped = [r for r in output if r.duplicate_group_id is not None]
        unique = [r for r in output if r.duplicate_group_id is None]
        duplicates = [r for r in grouped if not r.is_base_record]

        elapsed = time.monotonic() - t0
        logger.info(
            "Pipeline done: %d input, %d unique, %d duplicates in %.2fs",
            len(records),
            len(unique) + len(set(r.duplicate_group_id for r in grouped)),
            len(duplicates),
            elapsed,
        )

        return DeduplicationResult(
            records=output,
            total_input=len(records),
            total_unique=len(unique) + len(set(r.duplicate_group_id for r in grouped if r.duplicate_group_id)),
            total_duplicates=len(duplicates),
            needs_review_count=len(needs_review_indices),
            processing_time_seconds=elapsed,
            quarantine=quarantine,
        )
