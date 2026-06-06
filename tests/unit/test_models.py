"""Unit tests for Pydantic models."""

import pytest
from pydantic import ValidationError

from dedup.models import (
    DeduplicationResult,
    FeedbackRequest,
    RecordWithGroup,
    SeverityLevel,
    VulnerabilityRecord,
)


def make_record(**kwargs) -> VulnerabilityRecord:
    base = {
        "payload": {"name": "Test vuln", "description": "Some description"},
        "template_id": "test-001",
    }
    base.update(kwargs)
    return VulnerabilityRecord.model_validate(base)


class TestSeverityLevel:
    def test_to_int_ordering(self):
        assert SeverityLevel.low.to_int() < SeverityLevel.medium.to_int()
        assert SeverityLevel.medium.to_int() < SeverityLevel.high.to_int()
        assert SeverityLevel.high.to_int() < SeverityLevel.critical.to_int()


class TestVulnerabilityRecord:
    def test_defaults_assigned(self):
        rec = make_record()
        assert rec.record_id  # UUID auto-assigned
        assert rec.payload.severity == SeverityLevel.medium

    def test_text_for_ir(self):
        rec = make_record()
        assert "Test vuln" in rec.text_for_ir

    def test_endpoint_ip_port(self):
        rec = make_record()
        rec.origin_entity.ip = "1.2.3.4"
        rec.origin_entity.port = 8080
        assert rec.endpoint == "1.2.3.4:8080"

    def test_endpoint_none_when_no_ip(self):
        rec = make_record()
        assert rec.endpoint is None

    def test_payload_ip_extracts_to_origin_entity(self):
        data = {
            "payload": {
                "name": "Test",
                "ip": "10.0.0.1",
            }
        }
        rec = VulnerabilityRecord.model_validate(data)
        assert rec.origin_entity.ip == "10.0.0.1"

    def test_invalid_severity_raises(self):
        with pytest.raises(ValidationError):
            VulnerabilityRecord.model_validate(
                {"payload": {"name": "x", "severity": "extreme"}}
            )

    def test_timestamp_from_string(self):
        rec = VulnerabilityRecord.model_validate(
            {
                "payload": {"name": "x"},
                "timestamp": "2024-03-01T12:00:00Z",
            }
        )
        assert rec.timestamp.year == 2024

    def test_extra_fields_allowed(self):
        rec = VulnerabilityRecord.model_validate(
            {"payload": {"name": "x"}, "unknown_field": "value"}
        )
        assert rec  # no exception


class TestRecordWithGroup:
    def test_inherits_vulnerability_record(self):
        rec = RecordWithGroup.model_validate(
            {"payload": {"name": "y"}, "duplicate_group_id": "abc", "is_base_record": True}
        )
        assert rec.duplicate_group_id == "abc"
        assert rec.is_base_record is True
        assert rec.needs_review is False


class TestDeduplicationResult:
    def test_empty_result(self):
        r = DeduplicationResult()
        assert r.total_input == 0
        assert r.records == []
        assert r.quarantine == []


class TestFeedbackRequest:
    def test_requires_record_id_and_confirmed(self):
        fb = FeedbackRequest(record_id="abc", confirmed=True)
        assert fb.record_id == "abc"

    def test_missing_record_id_raises(self):
        with pytest.raises(ValidationError):
            FeedbackRequest(confirmed=True)
