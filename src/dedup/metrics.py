"""4-level quality metric system for the deduplication pipeline.

Metrics (per diploma):
  Level 1 — Classification:  Precision, Recall, F1-score
  Level 2 — Error rate:      False Merge Rate (FMR), False Split Rate (FSR)
  Level 3 — Expert opinion:  Expert Agreement Rate (EAR)
  Level 4 — Efficiency:      Deduplication Ratio (DR)

All functions operate on flat arrays of group-id labels or binary labels,
so they have no dependency on the full pipeline — easy to test and reuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass
class ClassificationMetrics:
    """Level 1 — pair-level classification metrics."""
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / total if total > 0 else 0.0


@dataclass
class DeduplicationMetrics:
    """Complete metric report for one evaluation run."""

    # Level 1
    classification: ClassificationMetrics = field(
        default_factory=ClassificationMetrics
    )

    # Level 2
    false_merge_rate: float = 0.0      # FMR = FP / (TP + FP)  (merged non-dups)
    false_split_rate: float = 0.0      # FSR = FN / (TP + FN)  (missed dups)

    # Level 3
    expert_agreement_rate: float = 0.0  # EAR = agreed / total_feedback

    # Level 4
    deduplication_ratio: float = 0.0    # DR = total_input / total_unique

    def as_dict(self) -> dict[str, float]:
        c = self.classification
        return {
            "precision": c.precision,
            "recall": c.recall,
            "f1": c.f1,
            "accuracy": c.accuracy,
            "false_merge_rate": self.false_merge_rate,
            "false_split_rate": self.false_split_rate,
            "expert_agreement_rate": self.expert_agreement_rate,
            "deduplication_ratio": self.deduplication_ratio,
        }

    def passes_targets(self) -> bool:
        """Return True when all diploma target thresholds are met."""
        return (
            self.classification.f1 >= 0.658          # weakest target (heterogeneous)
            and self.false_merge_rate <= 0.07         # weakest target
            and self.expert_agreement_rate >= 0.89
            and self.deduplication_ratio >= 1.68
        )


# ── Level 1: classification ───────────────────────────────────────────────────

def compute_classification(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> ClassificationMetrics:
    """Compute TP/FP/FN/TN from binary duplicate labels (1=dup, 0=not dup)."""
    tp = fp = fn = tn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        else:
            tn += 1
    return ClassificationMetrics(tp=tp, fp=fp, fn=fn, tn=tn)


# ── Level 2: error rates ──────────────────────────────────────────────────────

def compute_false_merge_rate(cm: ClassificationMetrics) -> float:
    """FMR = FP / (TP + FP) — proportion of 'duplicate' verdicts that were wrong."""
    denom = cm.tp + cm.fp
    return cm.fp / denom if denom > 0 else 0.0


def compute_false_split_rate(cm: ClassificationMetrics) -> float:
    """FSR = FN / (TP + FN) — proportion of true duplicates that were missed."""
    denom = cm.tp + cm.fn
    return cm.fn / denom if denom > 0 else 0.0


# ── Level 3: expert agreement ─────────────────────────────────────────────────

def compute_expert_agreement_rate(
    confirmed_count: int,
    total_feedback: int,
) -> float:
    """EAR = confirmed / total_feedback (operator feedback vs system decision)."""
    if total_feedback == 0:
        return 0.0
    return confirmed_count / total_feedback


# ── Level 4: deduplication ratio ─────────────────────────────────────────────

def compute_deduplication_ratio(total_input: int, total_unique: int) -> float:
    """DR = total_input / total_unique.

    DR > 1 means duplicates were found; DR = 1 means no duplicates.
    """
    if total_unique == 0:
        return 0.0
    return total_input / total_unique


# ── Convenience: build full report ───────────────────────────────────────────

def evaluate(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    total_input: int = 0,
    total_unique: int = 0,
    confirmed_feedback: int = 0,
    total_feedback: int = 0,
) -> DeduplicationMetrics:
    """Build a complete DeduplicationMetrics from prediction arrays + run stats."""
    cm = compute_classification(y_true, y_pred)
    return DeduplicationMetrics(
        classification=cm,
        false_merge_rate=compute_false_merge_rate(cm),
        false_split_rate=compute_false_split_rate(cm),
        expert_agreement_rate=compute_expert_agreement_rate(
            confirmed_feedback, total_feedback
        ),
        deduplication_ratio=compute_deduplication_ratio(total_input, total_unique),
    )


# ── Group-level helpers ───────────────────────────────────────────────────────

def groups_to_pair_labels(
    true_groups: Sequence[str | None],
    pred_groups: Sequence[str | None],
) -> tuple[list[int], list[int]]:
    """Convert group-id assignments to per-pair binary labels.

    For every upper-triangle pair (i, j):
      y_true[k] = 1 iff true_groups[i] == true_groups[j] (and not None)
      y_pred[k] = 1 iff pred_groups[i] == pred_groups[j] (and not None)
    """
    n = len(true_groups)
    y_true: list[int] = []
    y_pred: list[int] = []
    for i in range(n):
        for j in range(i + 1, n):
            y_true.append(
                1 if (true_groups[i] is not None and true_groups[i] == true_groups[j])
                else 0
            )
            y_pred.append(
                1 if (pred_groups[i] is not None and pred_groups[i] == pred_groups[j])
                else 0
            )
    return y_true, y_pred
