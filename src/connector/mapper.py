"""Bidirectional mapper: DefectDojo Finding <-> VulnerabilityRecord.

Mapping table (from diploma):
    payload.name          <-> title
    payload.description   <-> description
    payload.severity      <-> severity (case-normalised)
    payload.tags          <-> tags
    template_id           <-> vuln_id_from_tool
    origin_entity.ip      <-> endpoints[].host  (first endpoint)
    timestamp             <-> date (ISO 8601)
    origin_entity.cve     <-> cve
    origin_entity.cpe     <-> (stored in metadata)
    issue_type            <-> found_by / test__test_type__name
    record_id             <-> metadata["dedup_record_id"]
    duplicate_group_id    <-> tags["dedup-group:<id>"]
    is_base_record        <-> duplicate=False  (base is not marked as dup)
    needs_review          <-> (stored in metadata)
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from dedup.models import RecordWithGroup, SeverityLevel, VulnerabilityRecord

# DefectDojo severity uses title-case
_DD_SEVERITY_MAP: dict[str, SeverityLevel] = {
    "critical": SeverityLevel.critical,
    "high": SeverityLevel.high,
    "medium": SeverityLevel.medium,
    "low": SeverityLevel.low,
    "info": SeverityLevel.low,
    "informational": SeverityLevel.low,
}

_DEDUP_GROUP_TAG_RE = re.compile(r"^dedup-group:(.+)$")


# ── DefectDojo Finding → VulnerabilityRecord ──────────────────────────────────

def finding_to_record(finding: dict[str, Any]) -> VulnerabilityRecord:
    """Convert a DefectDojo Finding dict to a VulnerabilityRecord."""
    # Severity
    dd_sev = str(finding.get("severity", "medium")).lower()
    severity = _DD_SEVERITY_MAP.get(dd_sev, SeverityLevel.medium)

    # Tags — filter out dedup-group tags
    raw_tags: list[str] = finding.get("tags", []) or []
    tags = [t for t in raw_tags if not _DEDUP_GROUP_TAG_RE.match(str(t))]

    # Endpoint → ip
    ip: str | None = None
    endpoints = finding.get("endpoints") or []
    if endpoints and isinstance(endpoints[0], dict):
        ip = endpoints[0].get("host") or endpoints[0].get("ip")

    # Timestamp
    date_str = finding.get("date") or finding.get("created")
    timestamp: datetime
    if date_str:
        try:
            timestamp = datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
        except ValueError:
            timestamp = datetime.now(timezone.utc)
    else:
        timestamp = datetime.now(timezone.utc)

    # Metadata — preserve everything that doesn't have a dedicated field
    metadata: dict[str, Any] = {
        "defectdojo_id": finding.get("id"),
        "defectdojo_url": finding.get("url"),
        "false_p": finding.get("false_p"),
        "active": finding.get("active"),
        "verified": finding.get("verified"),
    }
    metadata.update(finding.get("metadata") or {})

    record_id = str(finding.get("metadata", {}).get("dedup_record_id") or "")

    data: dict[str, Any] = {
        "payload": {
            "name": finding.get("title", "Untitled"),
            "description": finding.get("description", ""),
            "severity": severity.value,
            "tags": tags,
        },
        "template_id": finding.get("vuln_id_from_tool", "") or "",
        "timestamp": timestamp,
        "issue_type": _extract_issue_type(finding),
        "origin_entity": {
            "ip": ip,
            "cve": finding.get("cve"),
        },
        "metadata": metadata,
    }
    if record_id:
        data["record_id"] = record_id

    return VulnerabilityRecord.model_validate(data)


def _extract_issue_type(finding: dict[str, Any]) -> str | None:
    """Try to extract scanner name from nested test/test_type structure."""
    try:
        return finding["test"]["test_type"]["name"]
    except (KeyError, TypeError):
        pass
    return finding.get("found_by") or finding.get("issue_type")


# ── RecordWithGroup → DefectDojo Finding PATCH payload ───────────────────────

def record_to_finding_patch(record: RecordWithGroup) -> dict[str, Any]:
    """Build a PATCH payload to push dedup results back to DefectDojo.

    Fields updated:
    - duplicate / duplicate_finding  (base record = not duplicate)
    - tags: add "dedup-group:<id>" tag
    - metadata: dedup fields
    """
    patch: dict[str, Any] = {}

    if record.duplicate_group_id is not None:
        patch["duplicate"] = not record.is_base_record
        # DefectDojo expects an integer finding ID for duplicate_finding;
        # we store record_id in metadata and let the connector resolve it.
        patch["tags"] = [f"dedup-group:{record.duplicate_group_id}"]
    else:
        patch["duplicate"] = False

    patch["metadata"] = {
        "dedup_record_id": record.record_id,
        "dedup_group_id": record.duplicate_group_id,
        "is_base_record": record.is_base_record,
        "needs_review": record.needs_review,
    }
    return patch


# ── Helpers for batch operations ──────────────────────────────────────────────

def findings_to_records(findings: list[dict[str, Any]]) -> list[VulnerabilityRecord]:
    """Convert a list of DefectDojo findings to VulnerabilityRecords.

    Invalid findings are skipped with a warning rather than raising.
    """
    import logging
    logger = logging.getLogger(__name__)
    records: list[VulnerabilityRecord] = []
    for f in findings:
        try:
            records.append(finding_to_record(f))
        except Exception as exc:
            logger.warning("Skipping invalid finding id=%s: %s", f.get("id"), exc)
    return records
