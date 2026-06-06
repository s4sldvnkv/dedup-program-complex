"""IR step: TF-IDF vectorization + cosine-similarity candidate filtering."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from dedup.models import VulnerabilityRecord
from dedup.preprocessing import normalize


@dataclass
class IRFilter:
    """Fits TF-IDF on the corpus and returns candidate duplicate pairs."""

    ir_threshold: float = 0.75
    min_df: int = 1          # lowered from 5 to work on small fixture sets
    max_df: float = 0.95

    _vectorizer: TfidfVectorizer = field(init=False, repr=False)
    _matrix: np.ndarray | None = field(default=None, init=False, repr=False)
    _records: list[VulnerabilityRecord] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._vectorizer = TfidfVectorizer(
            min_df=self.min_df,
            max_df=self.max_df,
            sublinear_tf=True,
        )

    def fit_transform(self, records: list[VulnerabilityRecord]) -> np.ndarray:
        """Fit the vectorizer on *records* and return the TF-IDF matrix."""
        self._records = records
        corpus = [normalize(r.text_for_ir) for r in records]
        n = len(corpus)
        if n == 0:
            import scipy.sparse as sp
            self._matrix = sp.csr_matrix((0, 0))
            return self._matrix
        # For small corpora max_df=0.95 can produce max_df_count < min_df_count.
        # Use a vectorizer without max_df restriction when corpus is tiny.
        if n <= 10:
            vec = TfidfVectorizer(min_df=1, max_df=1.0, sublinear_tf=True)
        else:
            vec = self._vectorizer
        self._matrix = vec.fit_transform(corpus)
        return self._matrix

    def candidate_pairs(self) -> list[tuple[int, int, float]]:
        """Return (i, j, cosine_score) for all pairs above *ir_threshold*.

        Only upper-triangle pairs are returned (i < j).
        """
        if self._matrix is None:
            raise RuntimeError("Call fit_transform first.")
        n = self._matrix.shape[0]
        if n == 0:
            return []

        sim = cosine_similarity(self._matrix)
        pairs: list[tuple[int, int, float]] = []
        for i in range(n):
            for j in range(i + 1, n):
                score = float(sim[i, j])
                if score >= self.ir_threshold:
                    pairs.append((i, j, score))
        return pairs

    def cosine_score(self, i: int, j: int) -> float:
        """Return cosine similarity between records at positions *i* and *j*."""
        if self._matrix is None:
            raise RuntimeError("Call fit_transform first.")
        vi = self._matrix[i]
        vj = self._matrix[j]
        return float(cosine_similarity(vi, vj)[0, 0])
