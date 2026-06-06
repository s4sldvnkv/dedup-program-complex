"""Unit tests for the 4-level metric system."""

from __future__ import annotations

import pytest

from dedup.metrics import (
    ClassificationMetrics,
    DeduplicationMetrics,
    compute_classification,
    compute_deduplication_ratio,
    compute_expert_agreement_rate,
    compute_false_merge_rate,
    compute_false_split_rate,
    evaluate,
    groups_to_pair_labels,
)


# ── Level 1: classification ───────────────────────────────────────────────────

class TestClassificationMetrics:
    def test_perfect_prediction(self):
        cm = compute_classification([1, 1, 0, 0], [1, 1, 0, 0])
        assert cm.tp == 2
        assert cm.fp == 0
        assert cm.fn == 0
        assert cm.tn == 2
        assert cm.f1 == pytest.approx(1.0)
        assert cm.precision == pytest.approx(1.0)
        assert cm.recall == pytest.approx(1.0)

    def test_all_false_positives(self):
        cm = compute_classification([0, 0, 0], [1, 1, 1])
        assert cm.fp == 3
        assert cm.tp == 0
        assert cm.precision == pytest.approx(0.0)
        assert cm.f1 == pytest.approx(0.0)

    def test_all_false_negatives(self):
        cm = compute_classification([1, 1, 1], [0, 0, 0])
        assert cm.fn == 3
        assert cm.recall == pytest.approx(0.0)
        assert cm.f1 == pytest.approx(0.0)

    def test_mixed_prediction(self):
        # TP=2, FP=1, FN=1, TN=1
        y_true = [1, 1, 0, 1, 0]
        y_pred = [1, 1, 1, 0, 0]
        cm = compute_classification(y_true, y_pred)
        assert cm.tp == 2
        assert cm.fp == 1
        assert cm.fn == 1
        assert cm.tn == 1
        assert cm.precision == pytest.approx(2 / 3)
        assert cm.recall == pytest.approx(2 / 3)

    def test_empty_inputs(self):
        cm = compute_classification([], [])
        assert cm.f1 == pytest.approx(0.0)
        assert cm.precision == pytest.approx(0.0)
        assert cm.recall == pytest.approx(0.0)

    def test_accuracy(self):
        cm = compute_classification([1, 0, 1, 0], [1, 0, 0, 1])
        assert cm.accuracy == pytest.approx(0.5)


# ── Level 2: error rates ──────────────────────────────────────────────────────

class TestErrorRates:
    def test_fmr_zero_when_no_fp(self):
        cm = ClassificationMetrics(tp=3, fp=0, fn=1, tn=2)
        assert compute_false_merge_rate(cm) == pytest.approx(0.0)

    def test_fmr_one_when_all_fp(self):
        cm = ClassificationMetrics(tp=0, fp=3, fn=0, tn=0)
        assert compute_false_merge_rate(cm) == pytest.approx(1.0)

    def test_fmr_typical(self):
        cm = ClassificationMetrics(tp=8, fp=2, fn=1, tn=9)
        assert compute_false_merge_rate(cm) == pytest.approx(2 / 10)

    def test_fsr_zero_when_no_fn(self):
        cm = ClassificationMetrics(tp=5, fp=1, fn=0, tn=4)
        assert compute_false_split_rate(cm) == pytest.approx(0.0)

    def test_fsr_typical(self):
        cm = ClassificationMetrics(tp=7, fp=1, fn=3, tn=9)
        assert compute_false_split_rate(cm) == pytest.approx(3 / 10)

    def test_fmr_empty_denominator(self):
        cm = ClassificationMetrics(tp=0, fp=0, fn=5, tn=5)
        assert compute_false_merge_rate(cm) == pytest.approx(0.0)


# ── Level 3: expert agreement ─────────────────────────────────────────────────

class TestExpertAgreementRate:
    def test_perfect_agreement(self):
        assert compute_expert_agreement_rate(10, 10) == pytest.approx(1.0)

    def test_no_agreement(self):
        assert compute_expert_agreement_rate(0, 10) == pytest.approx(0.0)

    def test_partial_agreement(self):
        assert compute_expert_agreement_rate(7, 10) == pytest.approx(0.7)

    def test_zero_feedback(self):
        assert compute_expert_agreement_rate(0, 0) == pytest.approx(0.0)


# ── Level 4: deduplication ratio ─────────────────────────────────────────────

class TestDeduplicationRatio:
    def test_no_duplicates(self):
        assert compute_deduplication_ratio(10, 10) == pytest.approx(1.0)

    def test_half_duplicates(self):
        assert compute_deduplication_ratio(10, 5) == pytest.approx(2.0)

    def test_diploma_target(self):
        dr = compute_deduplication_ratio(168, 100)
        assert dr >= 1.68

    def test_zero_unique(self):
        assert compute_deduplication_ratio(10, 0) == pytest.approx(0.0)


# ── evaluate() convenience ────────────────────────────────────────────────────

class TestEvaluate:
    def test_returns_deduplication_metrics(self):
        result = evaluate(
            y_true=[1, 1, 0, 0],
            y_pred=[1, 1, 0, 0],
            total_input=10,
            total_unique=5,
            confirmed_feedback=8,
            total_feedback=10,
        )
        assert isinstance(result, DeduplicationMetrics)
        assert result.classification.f1 == pytest.approx(1.0)
        assert result.deduplication_ratio == pytest.approx(2.0)
        assert result.expert_agreement_rate == pytest.approx(0.8)

    def test_passes_targets_when_metrics_good(self):
        result = evaluate(
            y_true=[1] * 80 + [0] * 920,
            y_pred=[1] * 80 + [0] * 920,
            total_input=2400,
            total_unique=1200,
            confirmed_feedback=89,
            total_feedback=100,
        )
        assert result.passes_targets()

    def test_fails_targets_when_f1_low(self):
        result = evaluate(
            y_true=[1] * 10 + [0] * 90,
            y_pred=[0] * 100,        # all negative → F1=0
            total_input=100,
            total_unique=90,
            confirmed_feedback=89,
            total_feedback=100,
        )
        assert not result.passes_targets()


# ── groups_to_pair_labels ─────────────────────────────────────────────────────

class TestGroupsToPairLabels:
    def test_same_group_is_duplicate(self):
        true_groups = ["g1", "g1", None]
        pred_groups = ["g1", "g1", None]
        y_true, y_pred = groups_to_pair_labels(true_groups, pred_groups)
        # pair (0,1) → both in g1 → 1
        assert y_true[0] == 1
        assert y_pred[0] == 1

    def test_different_groups_not_duplicate(self):
        true_groups = ["g1", "g2"]
        pred_groups = ["g1", "g2"]
        y_true, y_pred = groups_to_pair_labels(true_groups, pred_groups)
        assert y_true[0] == 0
        assert y_pred[0] == 0

    def test_none_group_not_duplicate(self):
        true_groups = [None, None]
        pred_groups = [None, None]
        y_true, y_pred = groups_to_pair_labels(true_groups, pred_groups)
        assert y_true[0] == 0

    def test_n_pairs_is_n_choose_2(self):
        groups = ["g1", "g2", "g3", "g1"]
        y_true, y_pred = groups_to_pair_labels(groups, groups)
        # C(4,2) = 6
        assert len(y_true) == 6

    def test_false_merge_detected(self):
        true_groups = ["g1", "g2"]   # actually different
        pred_groups = ["g1", "g1"]   # incorrectly merged
        y_true, y_pred = groups_to_pair_labels(true_groups, pred_groups)
        assert y_true[0] == 0  # true: not dup
        assert y_pred[0] == 1  # pred: dup → FP
