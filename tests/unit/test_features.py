"""Unit tests for the 6-component feature extractor."""

import numpy as np
import pytest

from dedup.features import extract
from dedup.models import VulnerabilityRecord


def make_record(**kwargs) -> VulnerabilityRecord:
    base = {"payload": {"name": "vuln", "description": "desc"}}
    base.update(kwargs)
    return VulnerabilityRecord.model_validate(base)


class TestFeatureExtract:
    def test_shape(self):
        a = make_record()
        b = make_record()
        vec = extract(a, b, 0.5)
        assert vec.shape == (6,)
        assert vec.dtype == np.float64

    def test_cosine_passthrough(self):
        a = make_record()
        b = make_record()
        vec = extract(a, b, 0.9)
        assert vec[0] == pytest.approx(0.9)

    def test_template_match(self):
        a = make_record(template_id="abc")
        b = make_record(template_id="abc")
        vec = extract(a, b, 0.0)
        assert vec[1] == 1.0

    def test_template_mismatch(self):
        a = make_record(template_id="abc")
        b = make_record(template_id="xyz")
        vec = extract(a, b, 0.0)
        assert vec[1] == 0.0

    def test_endpoint_match(self):
        a = make_record()
        b = make_record()
        a.origin_entity.ip = "1.2.3.4"
        a.origin_entity.port = 443
        b.origin_entity.ip = "1.2.3.4"
        b.origin_entity.port = 443
        vec = extract(a, b, 0.0)
        assert vec[2] == 1.0

    def test_jaccard_tags_identical(self):
        a = make_record()
        b = make_record()
        a.payload.tags = ["sqli", "web"]
        b.payload.tags = ["sqli", "web"]
        vec = extract(a, b, 0.0)
        assert vec[3] == pytest.approx(1.0)

    def test_jaccard_tags_disjoint(self):
        a = make_record()
        b = make_record()
        a.payload.tags = ["sqli"]
        b.payload.tags = ["xss"]
        vec = extract(a, b, 0.0)
        assert vec[3] == pytest.approx(0.0)

    def test_time_delta_zero(self):
        a = make_record(timestamp="2024-01-01T00:00:00Z")
        b = make_record(timestamp="2024-01-01T00:00:00Z")
        vec = extract(a, b, 0.0)
        assert vec[4] == pytest.approx(1.0)

    def test_time_delta_beyond_window(self):
        a = make_record(timestamp="2024-01-01T00:00:00Z")
        b = make_record(timestamp="2024-03-01T00:00:00Z")
        vec = extract(a, b, 0.0)
        assert vec[4] == pytest.approx(0.0)

    def test_severity_same(self):
        a = make_record()
        b = make_record()
        vec = extract(a, b, 0.0)
        assert vec[5] == pytest.approx(0.0)

    def test_severity_max_diff(self):
        a = make_record()
        b = make_record()
        a.payload.severity = "low"  # type: ignore
        b.payload.severity = "critical"  # type: ignore
        # Need to re-validate to trigger enum coercion
        a = VulnerabilityRecord.model_validate({**a.model_dump(), "payload": {**a.payload.model_dump(), "severity": "low"}})
        b = VulnerabilityRecord.model_validate({**b.model_dump(), "payload": {**b.payload.model_dump(), "severity": "critical"}})
        vec = extract(a, b, 0.0)
        assert vec[5] == pytest.approx(1.0)
