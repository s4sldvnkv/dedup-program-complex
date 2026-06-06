"""Integration-style unit tests for the full pipeline."""

import json
from pathlib import Path

import pytest

from dedup.models import VulnerabilityRecord
from dedup.pipeline import DeduplicationPipeline

FIXTURES = Path(__file__).parent.parent / "fixtures" / "sample_records.json"


def load_fixtures() -> list[VulnerabilityRecord]:
    items = json.loads(FIXTURES.read_text())
    return [VulnerabilityRecord.model_validate(item) for item in items]


@pytest.fixture
def pipeline():
    return DeduplicationPipeline(ir_threshold=0.5, ml_threshold=0.6)


class TestPipelineRun:
    def test_empty_input(self, pipeline):
        result = pipeline.run([])
        assert result.total_input == 0
        assert result.records == []

    def test_single_record_not_duplicate(self, pipeline):
        records = load_fixtures()[:1]
        result = pipeline.run(records)
        assert result.total_input == 1
        assert result.records[0].duplicate_group_id is None
        assert result.records[0].is_base_record is False

    def test_output_count_matches_input(self, pipeline):
        records = load_fixtures()
        result = pipeline.run(records)
        assert len(result.records) == len(records)

    def test_obvious_duplicates_grouped(self, pipeline):
        """Records 0 and 1 in the fixture are near-identical — expect same group."""
        records = load_fixtures()
        result = pipeline.run(records)
        r0 = next(r for r in result.records if r.record_id == "11111111-1111-1111-1111-111111111111")
        r1 = next(r for r in result.records if r.record_id == "22222222-2222-2222-2222-222222222222")
        assert r0.duplicate_group_id is not None
        assert r0.duplicate_group_id == r1.duplicate_group_id

    def test_base_record_is_earliest(self, pipeline):
        records = load_fixtures()
        result = pipeline.run(records)
        # Find a group that has a base record
        groups: dict[str, list] = {}
        for r in result.records:
            if r.duplicate_group_id:
                groups.setdefault(r.duplicate_group_id, []).append(r)
        for group_records in groups.values():
            base = [r for r in group_records if r.is_base_record]
            assert len(base) == 1
            non_base = [r for r in group_records if not r.is_base_record]
            for nb in non_base:
                assert base[0].timestamp <= nb.timestamp

    def test_processing_time_recorded(self, pipeline):
        records = load_fixtures()
        result = pipeline.run(records)
        assert result.processing_time_seconds is not None
        assert result.processing_time_seconds >= 0

    def test_dissimilar_records_not_grouped(self, pipeline):
        """Record 2 (SSH port) and record 3 (XSS) are unrelated — should not share a group."""
        records = load_fixtures()
        result = pipeline.run(records)
        r2 = next(r for r in result.records if r.record_id == "33333333-3333-3333-3333-333333333333")
        r3 = next(r for r in result.records if r.record_id == "44444444-4444-4444-4444-444444444444")
        assert r2.duplicate_group_id != r3.duplicate_group_id or (
            r2.duplicate_group_id is None and r3.duplicate_group_id is None
        )
