"""ML duplicate classifier wrapping scikit-learn LogisticRegression."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


class DuplicateClassifier:
    """Thin wrapper around LogisticRegression for duplicate detection.

    In production the model is loaded from *model_path*.
    If the file does not exist (fresh install), a synthetic stub is
    initialised so the pipeline can run without real training data.
    """

    def __init__(
        self,
        ml_threshold: float = 0.85,
        model_path: Path | str | None = None,
    ) -> None:
        self.ml_threshold = ml_threshold
        self.model_path = Path(model_path) if model_path else None
        self._model: LogisticRegression = self._load_or_init()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_or_init(self) -> LogisticRegression:
        if self.model_path and self.model_path.exists():
            with self.model_path.open("rb") as fh:
                return pickle.load(fh)  # noqa: S301
        return self._stub_model()

    @staticmethod
    def _stub_model() -> LogisticRegression:
        """Return a LogisticRegression fitted on minimal synthetic data.

        The stub assigns positive weight to features 0 (cosine), 1 (template),
        2 (endpoint), 3 (tags) and negative weight to features 4 and 5
        (time and severity difference), reflecting domain intuition.
        This is intentionally naive — retrain with real labelled data.
        """
        model = LogisticRegression(max_iter=1000, solver="lbfgs")
        # 8 synthetic pairs: 4 obvious duplicates, 4 obvious non-duplicates
        X = np.array(
            [
                # duplicates (label=1)
                [0.95, 1.0, 1.0, 0.8, 0.9, 0.0],
                [0.90, 1.0, 1.0, 0.7, 0.8, 0.0],
                [0.88, 0.0, 1.0, 0.6, 0.85, 0.0],
                [0.82, 1.0, 0.0, 0.9, 0.95, 0.33],
                # non-duplicates (label=0)
                [0.30, 0.0, 0.0, 0.1, 0.2, 1.0],
                [0.20, 0.0, 0.0, 0.0, 0.1, 0.67],
                [0.50, 0.0, 0.0, 0.0, 0.5, 0.33],
                [0.40, 1.0, 0.0, 0.0, 0.3, 1.0],
            ],
            dtype=np.float64,
        )
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        model.fit(X, y)
        return model

    def save(self, path: Path | str | None = None) -> None:
        target = Path(path) if path else self.model_path
        if target is None:
            raise ValueError("No model_path configured.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            pickle.dump(self._model, fh)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, features: np.ndarray) -> float:
        """Return probability of *features* being a duplicate pair."""
        X = features.reshape(1, -1)
        proba = self._model.predict_proba(X)
        # class ordering: 0=non-dup, 1=dup
        classes = list(self._model.classes_)
        dup_idx = classes.index(1)
        return float(proba[0, dup_idx])

    def is_duplicate(self, features: np.ndarray) -> tuple[bool, float]:
        """Return (is_duplicate, confidence)."""
        confidence = self.predict_proba(features)
        return confidence >= self.ml_threshold, confidence

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Re-train on new labelled data."""
        self._model.fit(X, y)
