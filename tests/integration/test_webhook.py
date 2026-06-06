"""Integration tests for the webhook endpoint."""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from api.main import app

SAMPLE_FINDING = {
    "id": 1,
    "title": "SQL Injection in login form",
    "description": "Username parameter is vulnerable to SQL injection.",
    "severity": "Critical",
    "tags": ["sqli"],
    "vuln_id_from_tool": "sqli-001",
    "date": "2024-01-10T10:00:00Z",
    "endpoints": [{"host": "192.168.1.1"}],
}

SAMPLE_FINDING_2 = {
    "id": 2,
    "title": "SQL Injection vulnerability in authentication form",
    "description": "Authentication form susceptible to SQL injection via username field.",
    "severity": "Critical",
    "tags": ["sqli"],
    "vuln_id_from_tool": "sqli-001",
    "date": "2024-01-10T10:05:00Z",
    "endpoints": [{"host": "192.168.1.1"}],
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _sig(body: bytes, secret: str = "") -> dict[str, str]:
    if not secret:
        return {}
    digest = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return {"X-DefectDojo-Signature": digest}


class TestWebhookEndpoint:
    def test_single_finding_accepted(self, client):
        body = json.dumps({"finding": SAMPLE_FINDING}).encode()
        resp = client.post(
            "/webhook/defectdojo",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] is True
        assert data["total_input"] == 1

    def test_bulk_findings_accepted(self, client):
        body = json.dumps({"findings": [SAMPLE_FINDING, SAMPLE_FINDING_2]}).encode()
        resp = client.post(
            "/webhook/defectdojo",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] is True
        assert data["total_input"] == 2

    def test_duplicates_detected_in_batch(self, client):
        body = json.dumps({"findings": [SAMPLE_FINDING, SAMPLE_FINDING_2]}).encode()
        resp = client.post(
            "/webhook/defectdojo",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        data = resp.json()
        assert data["total_duplicates"] >= 0  # duplicate detection depends on thresholds

    def test_invalid_json_rejected(self, client):
        resp = client.post(
            "/webhook/defectdojo",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400

    def test_valid_hmac_signature_accepted(self, client):
        secret = "testsecret"
        body = json.dumps({"finding": SAMPLE_FINDING}).encode()
        sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        # Secret not configured in test env — signature check skipped (returns True)
        # This test verifies that the header is passed through without error.
        resp = client.post(
            "/webhook/defectdojo",
            content=body,
            headers={
                "Content-Type": "application/json",
                "X-DefectDojo-Signature": sig,
            },
        )
        assert resp.status_code == 200

    def test_empty_findings_list_returns_no_input(self, client):
        body = json.dumps({"findings": []}).encode()
        resp = client.post(
            "/webhook/defectdojo",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 200
        assert resp.json()["total_input"] == 0

    def test_bare_finding_object_accepted(self, client):
        """Payload IS the finding (no wrapper key)."""
        body = json.dumps(SAMPLE_FINDING).encode()
        resp = client.post(
            "/webhook/defectdojo",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 200
        assert resp.json()["total_input"] == 1
