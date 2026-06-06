"""Integration tests for the FastAPI application."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.auth import create_access_token
from api.config import get_api_config
from api.deps import get_pipeline
from api.main import app

FIXTURES = Path(__file__).parent.parent / "fixtures" / "sample_records.json"


# ── Helpers ────────────────────────────────────────────────────────────────────

def _token(subject: str = "test-user") -> str:
    cfg = get_api_config()
    return create_access_token(
        subject,
        secret=cfg.jwt_secret,
        algorithm=cfg.jwt_algorithm,
        expire_minutes=cfg.jwt_expire_minutes,
    )


def _auth_headers(subject: str = "test-user") -> dict[str, str]:
    return {"Authorization": f"Bearer {_token(subject)}"}


def _load_records() -> list[dict]:
    return json.loads(FIXTURES.read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ── /health ────────────────────────────────────────────────────────────────────

class TestHealth:
    def test_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_no_auth_required(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200


# ── /deduplicate ───────────────────────────────────────────────────────────────

class TestDeduplicate:
    def test_requires_auth(self, client):
        resp = client.post("/deduplicate", json={"records": _load_records()})
        assert resp.status_code == 401

    def test_invalid_token_rejected(self, client):
        resp = client.post(
            "/deduplicate",
            json={"records": _load_records()},
            headers={"Authorization": "Bearer not-a-real-token"},
        )
        assert resp.status_code == 401

    def test_successful_deduplication(self, client):
        resp = client.post(
            "/deduplicate",
            json={"records": _load_records()},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_input"] == 5
        assert len(body["records"]) == 5
        assert body["total_input"] >= body["total_unique"]

    def test_response_has_required_fields(self, client):
        resp = client.post(
            "/deduplicate",
            json={"records": _load_records()[:2]},
            headers=_auth_headers(),
        )
        body = resp.json()
        assert "records" in body
        assert "total_input" in body
        assert "total_unique" in body
        assert "total_duplicates" in body
        assert "needs_review_count" in body
        assert "quarantine" in body

    def test_each_record_has_group_fields(self, client):
        resp = client.post(
            "/deduplicate",
            json={"records": _load_records()},
            headers=_auth_headers(),
        )
        for rec in resp.json()["records"]:
            assert "duplicate_group_id" in rec
            assert "is_base_record" in rec
            assert "needs_review" in rec

    def test_obvious_duplicates_share_group(self, client):
        """Records 0 and 1 from fixtures are near-identical."""
        resp = client.post(
            "/deduplicate",
            json={"records": _load_records()},
            headers=_auth_headers(),
        )
        records = resp.json()["records"]
        r0 = next(r for r in records if r["record_id"] == "11111111-1111-1111-1111-111111111111")
        r1 = next(r for r in records if r["record_id"] == "22222222-2222-2222-2222-222222222222")
        assert r0["duplicate_group_id"] is not None
        assert r0["duplicate_group_id"] == r1["duplicate_group_id"]

    def test_empty_records_rejected(self, client):
        resp = client.post(
            "/deduplicate",
            json={"records": []},
            headers=_auth_headers(),
        )
        assert resp.status_code == 422

    def test_invalid_record_goes_to_quarantine(self, client):
        records = _load_records()
        records.append({"payload": {"name": ""}})  # name too short → validation error
        resp = client.post(
            "/deduplicate",
            json={"records": records},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["quarantine"]) >= 1

    def test_single_record_not_grouped(self, client):
        resp = client.post(
            "/deduplicate",
            json={"records": [_load_records()[2]]},  # SSH port record
            headers=_auth_headers(),
        )
        rec = resp.json()["records"][0]
        assert rec["duplicate_group_id"] is None


# ── /feedback ──────────────────────────────────────────────────────────────────

class TestFeedback:
    def test_requires_auth(self, client):
        resp = client.post(
            "/feedback",
            json={"record_id": "abc", "confirmed": True},
        )
        assert resp.status_code == 401

    def test_submit_confirmed_feedback(self, client):
        resp = client.post(
            "/feedback",
            json={"record_id": "11111111-1111-1111-1111-111111111111", "confirmed": True},
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["accepted"] is True
        assert body["record_id"] == "11111111-1111-1111-1111-111111111111"

    def test_submit_rejected_feedback_with_group(self, client):
        resp = client.post(
            "/feedback",
            json={
                "record_id": "22222222-2222-2222-2222-222222222222",
                "confirmed": False,
                "correct_group_id": None,
                "comment": "False positive — different asset",
            },
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        assert resp.json()["accepted"] is True

    def test_missing_record_id_rejected(self, client):
        resp = client.post(
            "/feedback",
            json={"confirmed": True},
            headers=_auth_headers(),
        )
        assert resp.status_code == 422

    def test_list_feedback_requires_auth(self, client):
        resp = client.get("/feedback")
        assert resp.status_code == 401

    def test_list_feedback_returns_entries(self, client):
        resp = client.get("/feedback", headers=_auth_headers())
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)
