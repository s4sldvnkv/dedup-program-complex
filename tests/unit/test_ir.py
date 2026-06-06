"""Unit tests for IR filter."""

import pytest

from dedup.ir import IRFilter
from dedup.models import VulnerabilityRecord


def make_record(name: str, desc: str = "") -> VulnerabilityRecord:
    return VulnerabilityRecord.model_validate(
        {"payload": {"name": name, "description": desc}}
    )


class TestIRFilter:
    def test_candidate_pairs_above_threshold(self):
        ir = IRFilter(ir_threshold=0.3)
        records = [
            make_record("SQL Injection in login form", "username parameter vulnerable sql attack"),
            make_record("SQL Injection in login endpoint", "username field exploitable sql injection"),
            make_record("SSH port open on server", "port 22 detected openssh"),
        ]
        ir.fit_transform(records)
        pairs = ir.candidate_pairs()
        assert any(i == 0 and j == 1 for i, j, _ in pairs)

    def test_unrelated_records_no_pair(self):
        ir = IRFilter(ir_threshold=0.6)
        records = [
            make_record("SQL Injection", "database attack"),
            make_record("Wireless signal strength", "radio frequency"),
        ]
        ir.fit_transform(records)
        pairs = ir.candidate_pairs()
        assert len(pairs) == 0

    def test_candidate_pairs_before_fit_raises(self):
        ir = IRFilter()
        with pytest.raises(RuntimeError):
            ir.candidate_pairs()

    def test_all_pairs_upper_triangle(self):
        ir = IRFilter(ir_threshold=0.0)
        records = [make_record(f"vuln {i}") for i in range(4)]
        ir.fit_transform(records)
        pairs = ir.candidate_pairs()
        for i, j, _ in pairs:
            assert i < j

    def test_cosine_score_self_is_one(self):
        ir = IRFilter()
        records = [make_record("SQL Injection login form exploit")]
        ir.fit_transform(records)
        score = ir.cosine_score(0, 0)
        assert score == pytest.approx(1.0)
