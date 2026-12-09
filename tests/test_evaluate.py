from __future__ import annotations

import logging
import math

import pandas as pd
import pytest

from backend.ml.evaluate import (
    evaluate_scores,
    lift_at_k,
    precision_at_k,
    recall_at_effort,
    recall_at_k,
)


def test_ranking_metrics_hand_computed() -> None:
    """precision_at_k, recall_at_k, and lift_at_k match hand-computed values."""
    # 10 items, 3 positives (base rate = 0.30).
    y_true = [1, 0, 1, 0, 0, 1, 0, 0, 0, 0]
    scores = [0.95, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]

    # Top 20% = 2 items (indices 0 and 1 -> 1 positive out of 2).
    assert precision_at_k(y_true, scores, frac=0.20) == pytest.approx(0.5)
    # 1 of 3 total positives captured in top 20%.
    assert recall_at_k(y_true, scores, frac=0.20) == pytest.approx(1.0 / 3.0)
    # Lift = 0.50 / 0.30 = 5/3.
    assert lift_at_k(y_true, scores, frac=0.20) == pytest.approx(0.5 / 0.3)

    # Top 10% = 1 item (index 0 -> 1 positive out of 1).
    assert precision_at_k(y_true, scores, frac=0.10) == pytest.approx(1.0)
    assert recall_at_k(y_true, scores, frac=0.10) == pytest.approx(1.0 / 3.0)
    assert lift_at_k(y_true, scores, frac=0.10) == pytest.approx(1.0 / 0.3)


def test_evaluate_scores_single_class_returns_nan(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Single-class labels return NaN ranking/AUC metrics and log a warning."""
    with caplog.at_level(logging.WARNING):
        metrics = evaluate_scores([0, 0, 0, 0], [0.9, 0.4, 0.2, 0.1])

    assert math.isnan(metrics["roc_auc"])
    assert math.isnan(metrics["pr_auc"])
    assert math.isnan(metrics["precision_at_10"])
    assert math.isnan(metrics["recall_at_10"])
    assert math.isnan(metrics["lift_at_10"])
    assert metrics["base_rate"] == pytest.approx(0.0)
    assert "Only one class present" in caplog.text


def test_precision_at_fixed_k_and_recall_at_effort() -> None:
    """Hand-computed precision@k (k=3, 5) and effort-aware recall@20%LOC match."""
    # Total nloc = 100 -> 20% effort budget = 20 nloc.
    df = pd.DataFrame(
        [
            {"score": 0.9, "nloc": 10, "label": 1},  # cumsum=10 <= 20 (found)
            {"score": 0.8, "nloc": 10, "label": 0},  # cumsum=20 <= 20
            {"score": 0.7, "nloc": 20, "label": 1},  # cumsum=40 > 20 (not reviewed)
            {"score": 0.6, "nloc": 30, "label": 1},
            {"score": 0.5, "nloc": 30, "label": 0},
        ]
    )
    assert precision_at_k(df["label"], df["score"], k=3) == pytest.approx(2.0 / 3.0)
    assert precision_at_k(df["label"], df["score"], k=5) == pytest.approx(3.0 / 5.0)
    # Clamping k > n_files should still work cleanly.
    assert precision_at_k(df["label"], df["score"], k=10) == pytest.approx(3.0 / 5.0)
    # 1 of 3 positives fits inside 20% LOC budget.
    assert recall_at_effort(df, "score", frac=0.2) == pytest.approx(1.0 / 3.0)


def test_paired_bootstrap_diff_excludes_zero_and_handles_nan() -> None:
    """paired_bootstrap_diff aligns cutoffs, ignores NaN pairs, and detects non-zero differences."""
    from backend.ml.evaluate import paired_bootstrap_diff

    a = {
        "2022-01-01": 0.72,
        "2022-04-01": 0.76,
        "2022-07-01": 0.74,
        "2022-10-01": 0.78,
        "2023-01-01": float("nan"),
    }
    b = {
        "2022-01-01": 0.62,
        "2022-04-01": 0.65,
        "2022-07-01": 0.64,
        "2022-10-01": 0.67,
        "2023-01-01": 0.61,
    }
    res = paired_bootstrap_diff(a, b, n_boot=2000, seed=0)
    assert res["n_cutoffs"] == 4
    assert res["mean_diff"] == pytest.approx(0.105)
    assert res["ci_low"] > 0.0
    assert res["ci_high"] > res["ci_low"]
    assert res["excludes_zero"] is True

    # Identical metric values except alternating +/- offsets -> CI includes 0.
    c = [0.60, 0.70, 0.60, 0.70, 0.60, 0.70]
    d = [0.65, 0.65, 0.65, 0.65, 0.65, 0.65]
    res_zero = paired_bootstrap_diff(c, d, n_boot=2000, seed=0)
    assert res_zero["mean_diff"] == pytest.approx(0.0)
    assert res_zero["excludes_zero"] is False
