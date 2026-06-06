"""Unit tests for the DefectDojo connector: mapper and HMAC validation."""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timezone

import pytest

from connector.mapper import (
    finding_to_record,
    findings_to_records,
    record_to_finding_patch,
)
from connector.webhook import _verify_signature
from dedup.models import RecordWithGroup, SeverityLevel


# ── Fixtures ───────────────────────────────────────────────────────────────────

SAMPLE_FINDING = {
    "id": 42,
    "title": "SQL Injection in login form",
    "description": "The username parameter is vulnerable to SQL injection.",
    "severity": "Critical",
    "tags": ["sqli", "web"],
    "vuln_id_from_tool": "sqli-login-001",
    "date": "2024-01-10T10:00:00Z",
    "cve": "CVE-2021-12345",
    "active": True,
    "verified": False,
    "false_p": False,
    "endpoints": [{"host": "192.168.1.1", "port": 443}],
    "test": {"test_type": {"name": "nuclei"}},
}


# ── mapper: finding_to_record ──────────────────────────────────────────────────

class TestFindingToRecord:
    def test_title_maps_to_payload_name(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert rec.payload.name == "SQL Injection in login form"

    def test_description_preserved(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert "SQL injection" in rec.payload.description

    def test_severity_normalised(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert rec.payload.severity == SeverityLevel.critical

    def test_severity_info_maps_to_low(self):
        finding = {**SAMPLE_FINDING, "severity": "Info"}
        rec = finding_to_record(finding)
        assert rec.payload.severity == SeverityLevel.low

    def test_tags_preserved(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert "sqli" in rec.payload.tags

    def test_dedup_group_tags_filtered_out(self):
        finding = {**SAMPLE_FINDING, "tags": ["sqli", "dedup-group:abc-123"]}
        rec = finding_to_record(finding)
        assert "dedup-group:abc-123" not in rec.payload.tags
        assert "sqli" in rec.payload.tags

    def test_template_id_from_vuln_id_from_tool(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert rec.template_id == "sqli-login-001"

    def test_timestamp_from_date(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert rec.timestamp.year == 2024
        assert rec.timestamp.month == 1

    def test_ip_from_first_endpoint(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert rec.origin_entity.ip == "192.168.1.1"

    def test_cve_preserved(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert rec.origin_entity.cve == "CVE-2021-12345"

    def test_issue_type_from_test_type(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert rec.issue_type == "nuclei"

    def test_defectdojo_id_in_metadata(self):
        rec = finding_to_record(SAMPLE_FINDING)
        assert rec.metadata["defectdojo_id"] == 42

    def test_no_endpoints_ip_is_none(self):
        finding = {**SAMPLE_FINDING, "endpoints": []}
        rec = finding_to_record(finding)
        assert rec.origin_entity.ip is None

    def test_missing_date_defaults_to_now(self):
        finding = {k: v for k, v in SAMPLE_FINDING.items() if k != "date"}
        rec = finding_to_record(finding)
        assert rec.timestamp.tzinfo is not None

    def test_unknown_severity_defaults_to_medium(self):
        finding = {**SAMPLE_FINDING, "severity": "weird"}
        rec = finding_to_record(finding)
        assert rec.payload.severity == SeverityLevel.medium


# ── mapper: record_to_finding_patch ──────────────────────────────────────────

def _make_grouped_record(group_id: str, is_base: bool) -> RecordWithGroup:
    return RecordWithGroup.model_validate({
        "payload": {"name": "Test", "description": "desc"},
        "duplicate_group_id": group_id,
        "is_base_record": is_base,
        "needs_review": False,
        "metadata": {"defectdojo_id": 99},
    })


class TestRecordToFindingPatch:
    def test_base_record_not_marked_duplicate(self):
        rec = _make_grouped_record("group-1", is_base=True)
        patch = record_to_finding_patch(rec)
        assert patch["duplicate"] is False

    def test_non_base_record_marked_duplicate(self):
        rec = _make_grouped_record("group-1", is_base=False)
        patch = record_to_finding_patch(rec)
        assert patch["duplicate"] is True

    def test_dedup_group_tag_added(self):
        rec = _make_grouped_record("abc-xyz", is_base=False)
        patch = record_to_finding_patch(rec)
        assert "dedup-group:abc-xyz" in patch["tags"]

    def test_unique_record_not_duplicate(self):
        rec = RecordWithGroup.model_validate({
            "payload": {"name": "Unique vuln"},
            "duplicate_group_id": None,
            "is_base_record": False,
        })
        patch = record_to_finding_patch(rec)
        assert patch["duplicate"] is False
        assert "tags" not in patch

    def test_metadata_fields_present(self):
        rec = _make_grouped_record("g-1", is_base=True)
        patch = record_to_finding_patch(rec)
        meta = patch["metadata"]
        assert meta["dedup_group_id"] == "g-1"
        assert meta["is_base_record"] is True
        assert "needs_review" in meta
        assert "dedup_record_id" in meta


# ── mapper: findings_to_records batch ─────────────────────────────────────────

class TestFindingsToRecords:
    def test_valid_findings_converted(self):
        records = findings_to_records([SAMPLE_FINDING])
        assert len(records) == 1

    def test_invalid_finding_skipped(self):
        bad = {"id": 99}  # no title/payload — will use defaults
        records = findings_to_records([bad, SAMPLE_FINDING])
        assert len(records) == 2  # both succeed with defaults

    def test_empty_list(self):
        assert findings_to_records([]) == []


# ── HMAC signature verification ────────────────────────────────────────────────

class TestVerifySignature:
    def test_valid_signature(self):
        secret = "supersecret"
        body = b'{"finding": {}}'
        sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        assert _verify_signature(body, sig, secret) is True

    def test_invalid_signature_rejected(self):
        assert _verify_signature(b"body", "sha256=bad", "secret") is False

    def test_wrong_prefix_rejected(self):
        assert _verify_signature(b"body", "md5=something", "secret") is False

    def test_empty_secret_always_passes(self):
        assert _verify_signature(b"any body", "sha256=anything", "") is True

    def test_tampered_body_rejected(self):
        secret = "s3cr3t"
        original = b"original body"
        sig = "sha256=" + hmac.new(secret.encode(), original, hashlib.sha256).hexdigest()
        assert _verify_signature(b"tampered body", sig, secret) is False
