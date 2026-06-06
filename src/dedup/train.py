"""Training and evaluation pipeline for the duplicate classifier.

Labelled dataset format (JSON array or NDJSON):
    Each item is a dict with two records + a label:
    {
        "record_a": { <VulnerabilityRecord fields> },
        "record_b": { <VulnerabilityRecord fields> },
        "label": 1   // 1 = duplicate, 0 = not duplicate
    }

Usage (CLI):
    dedup train --dataset data/labelled.json --output models/trained/classifier.pkl
    dedup train --dataset data/ --evaluate --output models/trained/classifier.pkl

Usage (Python):
    from dedup.train import TrainingPipeline
    tp = TrainingPipeline()
    metrics = tp.fit_from_file("data/labelled.json", save_path="models/trained/classifier.pkl")
    print(metrics.as_dict())
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from dedup.features import extract
from dedup.ir import IRFilter
from dedup.metrics import DeduplicationMetrics, compute_classification, evaluate
from dedup.ml import DuplicateClassifier
from dedup.models import VulnerabilityRecord
from dedup.preprocessing import normalize

logger = logging.getLogger(__name__)


# ── Data loading ──────────────────────────────────────────────────────────────

@dataclass
class LabelledPair:
    record_a: VulnerabilityRecord
    record_b: VulnerabilityRecord
    label: int  # 1 = duplicate, 0 = not duplicate


def load_labelled_pairs(path: Path) -> list[LabelledPair]:
    """Load labelled pairs from a JSON file or directory of JSON files."""
    files: list[Path] = []
    if path.is_dir():
        files = sorted(path.glob("*.json"))
    else:
        files = [path]

    pairs: list[LabelledPair] = []
    for f in files:
        raw = f.read_text(encoding="utf-8").strip()
        items = json.loads(raw) if raw.startswith("[") else [
            json.loads(line) for line in raw.splitlines() if line.strip()
        ]
        for item in items:
            try:
                pairs.append(LabelledPair(
                    record_a=VulnerabilityRecord.model_validate(item["record_a"]),
                    record_b=VulnerabilityRecord.model_validate(item["record_b"]),
                    label=int(item["label"]),
                ))
            except Exception as exc:
                logger.warning("Skipping invalid pair in %s: %s", f.name, exc)

    logger.info("Loaded %d labelled pairs from %s", len(pairs), path)
    return pairs


# ── Feature extraction ────────────────────────────────────────────────────────

def pairs_to_feature_matrix(pairs: list[LabelledPair]) -> tuple[np.ndarray, np.ndarray]:
    """Extract 6-dimensional feature matrix X and label vector y from pairs.

    Cosine similarity (feature 0) is computed via a fresh TF-IDF vectorizer
    fitted on the union of all record texts in the dataset.
    """
    # Build TF-IDF on all texts
    all_records: list[VulnerabilityRecord] = []
    for p in pairs:
        all_records.extend([p.record_a, p.record_b])

    ir = IRFilter(ir_threshold=0.0, min_df=1, max_df=1.0)
    ir.fit_transform(all_records)

    # Map record_id → index in all_records
    record_index: dict[str, int] = {
        r.record_id: i for i, r in enumerate(all_records)
    }

    X_rows: list[np.ndarray] = []
    y: list[int] = []

    for p in pairs:
        idx_a = record_index[p.record_a.record_id]
        idx_b = record_index[p.record_b.record_id]
        cosine = ir.cosine_score(idx_a, idx_b)
        feat = extract(p.record_a, p.record_b, cosine)
        X_rows.append(feat)
        y.append(p.label)

    return np.array(X_rows, dtype=np.float64), np.array(y, dtype=np.int32)


# ── Training pipeline ─────────────────────────────────────────────────────────

@dataclass
class TrainingResult:
    metrics: DeduplicationMetrics
    cv_f1_mean: float = 0.0
    cv_f1_std: float = 0.0
    n_pairs: int = 0
    n_positive: int = 0


class TrainingPipeline:
    """Trains and evaluates the LogisticRegression duplicate classifier."""

    def __init__(
        self,
        ml_threshold: float = 0.85,
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> None:
        self.ml_threshold = ml_threshold
        self.cv_folds = cv_folds
        self.random_state = random_state

    def fit_from_file(
        self,
        dataset_path: str | Path,
        *,
        save_path: str | Path | None = None,
        evaluate_cv: bool = True,
    ) -> TrainingResult:
        """Load pairs, train model, evaluate, optionally save."""
        pairs = load_labelled_pairs(Path(dataset_path))
        if not pairs:
            raise ValueError(f"No valid labelled pairs found in {dataset_path}")
        return self.fit(pairs, save_path=save_path, evaluate_cv=evaluate_cv)

    def fit(
        self,
        pairs: list[LabelledPair],
        *,
        save_path: str | Path | None = None,
        evaluate_cv: bool = True,
    ) -> TrainingResult:
        """Train on *pairs*, evaluate, and optionally save the model."""
        X, y = pairs_to_feature_matrix(pairs)
        n_positive = int(y.sum())
        logger.info(
            "Training: %d pairs (%d positive / %d negative)",
            len(pairs), n_positive, len(pairs) - n_positive,
        )

        # Cross-validation (only when enough samples per class)
        cv_f1_mean = cv_f1_std = 0.0
        if evaluate_cv and n_positive >= self.cv_folds and (len(pairs) - n_positive) >= self.cv_folds:
            cv_f1_mean, cv_f1_std = self._cross_validate(X, y)
            logger.info(
                "CV F1: %.4f ± %.4f (%d folds)", cv_f1_mean, cv_f1_std, self.cv_folds
            )

        # Final fit on full dataset
        model = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=self.random_state)
        model.fit(X, y)

        # Held-out evaluation (in-sample as baseline when no separate test set)
        y_prob = model.predict_proba(X)[:, list(model.classes_).index(1)]
        y_pred = (y_prob >= self.ml_threshold).astype(int)
        cm = compute_classification(y.tolist(), y_pred.tolist())
        from dedup.metrics import (
            compute_false_merge_rate,
            compute_false_split_rate,
            compute_deduplication_ratio,
        )
        metrics = DeduplicationMetrics(
            classification=cm,
            false_merge_rate=compute_false_merge_rate(cm),
            false_split_rate=compute_false_split_rate(cm),
            deduplication_ratio=compute_deduplication_ratio(
                total_input=len(pairs),
                total_unique=max(1, len(pairs) - n_positive),
            ),
        )
        logger.info("Train metrics: %s", metrics.as_dict())

        # Save
        if save_path:
            classifier = DuplicateClassifier(ml_threshold=self.ml_threshold)
            classifier._model = model
            classifier.save(save_path)
            logger.info("Model saved to %s", save_path)

        return TrainingResult(
            metrics=metrics,
            cv_f1_mean=cv_f1_mean,
            cv_f1_std=cv_f1_std,
            n_pairs=len(pairs),
            n_positive=n_positive,
        )

    def _cross_validate(self, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        model = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=self.random_state)
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        scores = cross_validate(model, X, y, cv=cv, scoring="f1", error_score=0.0)
        f1_scores = scores["test_score"]
        return float(f1_scores.mean()), float(f1_scores.std())

    def evaluate_on_file(
        self,
        dataset_path: str | Path,
        model_path: str | Path,
    ) -> TrainingResult:
        """Load a saved model and evaluate it on a labelled dataset."""
        pairs = load_labelled_pairs(Path(dataset_path))
        X, y = pairs_to_feature_matrix(pairs)
        classifier = DuplicateClassifier(
            ml_threshold=self.ml_threshold,
            model_path=model_path,
        )
        y_prob = np.array([classifier.predict_proba(X[i]) for i in range(len(X))])
        y_pred = (y_prob >= self.ml_threshold).astype(int)
        cm = compute_classification(y.tolist(), y_pred.tolist())
        from dedup.metrics import compute_false_merge_rate, compute_false_split_rate
        metrics = DeduplicationMetrics(
            classification=cm,
            false_merge_rate=compute_false_merge_rate(cm),
            false_split_rate=compute_false_split_rate(cm),
        )
        return TrainingResult(
            metrics=metrics,
            n_pairs=len(pairs),
            n_positive=int(y.sum()),
        )
