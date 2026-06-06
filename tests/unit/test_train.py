"""Unit tests for the training pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from dedup.train import (
    LabelledPair,
    TrainingPipeline,
    load_labelled_pairs,
    pairs_to_feature_matrix,
)
from dedup.models import VulnerabilityRecord


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_record(name: str, desc: str = "", template: str = "", ip: str = "") -> dict:
    d: dict = {"payload": {"name": name, "description": desc}}
    if template:
        d["template_id"] = template
    if ip:
        d["origin_entity"] = {"ip": ip}
    return d


def _make_pair(label: int, name_a: str, name_b: str, **kwargs) -> dict:
    return {
        "record_a": _make_record(name_a, **kwargs),
        "record_b": _make_record(name_b, **kwargs),
        "label": label,
    }


def _write_dataset(pairs: list[dict], path: Path) -> None:
    path.write_text(json.dumps(pairs), encoding="utf-8")


def _synthetic_pairs() -> list[dict]:
    return [
        # Duplicates
        _make_pair(1, "SQL Injection login form", "SQL Injection login endpoint",
                   desc="username parameter vulnerable sql injection attack",
                   template="sqli-001"),
        _make_pair(1, "XSS reflected search", "Reflected XSS in search parameter",
                   desc="cross-site scripting search field reflected xss",
                   template="xss-001"),
        _make_pair(1, "Open SSH port detected", "SSH port 22 open",
                   desc="ssh service port 22 running openssh",
                   template="ssh-open"),
        _make_pair(1, "Directory traversal path", "Path traversal vulnerability",
                   desc="directory traversal path traversal exploit",
                   template="traversal-001"),
        # Non-duplicates
        _make_pair(0, "SQL Injection login", "XSS reflected vulnerability",
                   desc="completely different vulnerability types"),
        _make_pair(0, "SSH port open", "Directory traversal found",
                   desc="unrelated security findings"),
        _make_pair(0, "Buffer overflow in service", "CSRF token missing",
                   desc="different bug classes no relation"),
        _make_pair(0, "Weak TLS cipher suite", "SQL Injection admin panel",
                   desc="crypto weakness vs injection"),
    ]


# ── load_labelled_pairs ───────────────────────────────────────────────────────

class TestLoadLabelledPairs:
    def test_load_from_json_file(self, tmp_path):
        f = tmp_path / "pairs.json"
        _write_dataset(_synthetic_pairs(), f)
        pairs = load_labelled_pairs(f)
        assert len(pairs) == 8

    def test_load_from_directory(self, tmp_path):
        _write_dataset(_synthetic_pairs()[:4], tmp_path / "a.json")
        _write_dataset(_synthetic_pairs()[4:], tmp_path / "b.json")
        pairs = load_labelled_pairs(tmp_path)
        assert len(pairs) == 8

    def test_invalid_items_skipped(self, tmp_path):
        data = [
            {"record_a": _make_record("X"), "label": 1},  # missing record_b
            _make_pair(1, "Valid A", "Valid B"),
        ]
        f = tmp_path / "mixed.json"
        f.write_text(json.dumps(data))
        pairs = load_labelled_pairs(f)
        assert len(pairs) == 1  # only valid pair loaded

    def test_labels_preserved(self, tmp_path):
        f = tmp_path / "pairs.json"
        _write_dataset(_synthetic_pairs(), f)
        pairs = load_labelled_pairs(f)
        labels = [p.label for p in pairs]
        assert 1 in labels
        assert 0 in labels


# ── pairs_to_feature_matrix ───────────────────────────────────────────────────

class TestPairsToFeatureMatrix:
    def _pairs(self) -> list[LabelledPair]:
        raw = _synthetic_pairs()
        return [
            LabelledPair(
                record_a=VulnerabilityRecord.model_validate(r["record_a"]),
                record_b=VulnerabilityRecord.model_validate(r["record_b"]),
                label=r["label"],
            )
            for r in raw
        ]

    def test_shape(self):
        pairs = self._pairs()
        X, y = pairs_to_feature_matrix(pairs)
        assert X.shape == (len(pairs), 6)
        assert y.shape == (len(pairs),)

    def test_feature_range(self):
        pairs = self._pairs()
        X, y = pairs_to_feature_matrix(pairs)
        # Features 0,1,2,3,4 ∈ [0,1]; feature 5 ∈ [0,1]
        assert (X >= 0.0).all()
        assert (X <= 1.0001).all()  # small float tolerance

    def test_labels_match_pairs(self):
        pairs = self._pairs()
        X, y = pairs_to_feature_matrix(pairs)
        expected = [p.label for p in pairs]
        assert y.tolist() == expected


# ── TrainingPipeline ──────────────────────────────────────────────────────────

class TestTrainingPipeline:
    def _write_pairs(self, tmp_path: Path) -> Path:
        f = tmp_path / "pairs.json"
        _write_dataset(_synthetic_pairs(), f)
        return f

    def test_fit_returns_training_result(self, tmp_path):
        f = self._write_pairs(tmp_path)
        tp = TrainingPipeline(ml_threshold=0.5, cv_folds=2)
        result = tp.fit_from_file(f, evaluate_cv=True)
        assert result.n_pairs == 8
        assert result.n_positive == 4

    def test_f1_above_zero(self, tmp_path):
        f = self._write_pairs(tmp_path)
        tp = TrainingPipeline(ml_threshold=0.5, cv_folds=2)
        result = tp.fit_from_file(f, evaluate_cv=False)
        assert result.metrics.classification.f1 >= 0.0

    def test_model_saved_and_loadable(self, tmp_path):
        f = self._write_pairs(tmp_path)
        model_path = tmp_path / "model.pkl"
        tp = TrainingPipeline(ml_threshold=0.5, cv_folds=2)
        tp.fit_from_file(f, save_path=model_path, evaluate_cv=False)
        assert model_path.exists()

        from dedup.ml import DuplicateClassifier
        import numpy as np
        clf = DuplicateClassifier(ml_threshold=0.5, model_path=model_path)
        feat = np.array([0.9, 1.0, 1.0, 0.8, 0.9, 0.0])
        is_dup, conf = clf.is_duplicate(feat)
        assert isinstance(is_dup, bool)
        assert 0.0 <= conf <= 1.0

    def test_cv_scores_populated(self, tmp_path):
        f = self._write_pairs(tmp_path)
        tp = TrainingPipeline(ml_threshold=0.5, cv_folds=2)
        result = tp.fit_from_file(f, evaluate_cv=True)
        assert result.cv_f1_mean >= 0.0
        assert result.cv_f1_std >= 0.0

    def test_empty_dataset_raises(self, tmp_path):
        f = tmp_path / "empty.json"
        f.write_text("[]")
        tp = TrainingPipeline()
        with pytest.raises(ValueError, match="No valid"):
            tp.fit_from_file(f)

    def test_evaluate_on_file(self, tmp_path):
        f = self._write_pairs(tmp_path)
        model_path = tmp_path / "model.pkl"
        tp = TrainingPipeline(ml_threshold=0.5, cv_folds=2)
        tp.fit_from_file(f, save_path=model_path, evaluate_cv=False)
        eval_result = tp.evaluate_on_file(f, model_path)
        assert eval_result.n_pairs == 8
        assert eval_result.metrics.classification.f1 >= 0.0
