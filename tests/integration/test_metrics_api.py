"""Integration tests for /metrics and /runs endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.auth import create_access_token
from api.config import get_api_config
from api.main import app

FIXTURES = Path(__file__).parent.parent / "fixtures" / "sample_records.json"


def _auth_headers() -> dict[str, str]:
    cfg = get_api_config()
    token = create_access_token("test-user", secret=cfg.jwt_secret)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestMetricsEndpoint:
    def test_requires_auth(self, client):
        assert client.get("/metrics").status_code == 401

    def test_returns_dict(self, client):
        resp = client.get("/metrics", headers=_auth_headers())
        assert resp.status_code == 200
        body = resp.json()
        assert "total_runs" in body
        assert "deduplication_ratio" in body
        assert "feedback" in body

    def test_feedback_has_ear(self, client):
        resp = client.get("/metrics", headers=_auth_headers())
        assert "expert_agreement_rate" in resp.json()["feedback"]

    def test_metrics_after_deduplication(self, client):
        # Run a deduplication first to generate some DB data
        records = json.loads(FIXTURES.read_text())
        client.post(
            "/deduplicate",
            json={"records": records},
            headers=_auth_headers(),
        )
        resp = client.get("/metrics", headers=_auth_headers())
        assert resp.status_code == 200


class TestRunsEndpoint:
    def test_requires_auth(self, client):
        assert client.get("/runs").status_code == 401

    def test_returns_list(self, client):
        resp = client.get("/runs", headers=_auth_headers())
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_run_has_required_fields(self, client):
        # Ensure at least one run exists
        records = json.loads(FIXTURES.read_text())
        client.post(
            "/deduplicate",
            json={"records": records},
            headers=_auth_headers(),
        )
        resp = client.get("/runs", headers=_auth_headers())
        runs = resp.json()
        if runs:
            run = runs[0]
            assert "id" in run
            assert "total_input" in run
            assert "source" in run

    def test_pagination_params_accepted(self, client):
        resp = client.get("/runs?limit=5&offset=0", headers=_auth_headers())
        assert resp.status_code == 200
