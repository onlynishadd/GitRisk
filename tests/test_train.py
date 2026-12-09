from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from backend.ml.train import (
    EXCLUDED,
    FEATURES,
    _format_paired_comparison_lines,
    chronological_split,
    count_valid_cutoffs,
    drop_generated,
    evaluate_holdout,
    main as train_main,
    resolve_auto_holdout,
    resolve_holdout_plan,
    select_sliding_train_cutoffs,
    shuffled_label_check,
    split_integrity_check,
)
from backend.pipeline.features import is_generated_data


def _make_synthetic_dataset(
    n_cutoffs: int = 10,
    step_days: int = 90,
    positives_per_cutoff: int = 2,
) -> pd.DataFrame:
    """Build a minimal synthetic multi-cutoff dataset for split tests."""
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n_cutoffs):
        cutoff = (start + timedelta(days=i * step_days)).date().isoformat()
        for j in range(5):
            rows.append(
                {
                    "file_path": f"pkg/f{j}.py",
                    "cutoff": cutoff,
                    "label": 1 if j < positives_per_cutoff else 0,
                    "n_bugfix_commits": 1 if j < positives_per_cutoff else 0,
                }
            )
    return pd.DataFrame(rows)


def test_features_and_excluded_disjoint() -> None:
    """No target or post-cutoff column may appear in FEATURES."""
    assert not (set(FEATURES) & set(EXCLUDED))
    assert "n_bugfix_commits" in EXCLUDED
    assert "label" in EXCLUDED


def test_chronological_split_ordering_and_purge() -> None:
    """Train cutoffs are strictly older than test and overlapping windows are purged."""
    # step_days=45 with window_days=90 means the train cutoff right before test overlaps.
    df = _make_synthetic_dataset(n_cutoffs=8, step_days=45)
    # Shuffle rows first to prove split relies on cutoff dates, not row position.
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    train_df, test_df = chronological_split(shuffled, n_test_cutoffs=2, window_days=90)

    train_cutoffs = sorted(train_df["cutoff"].unique())
    test_cutoffs = sorted(test_df["cutoff"].unique())
    assert pd.Timestamp(train_cutoffs[-1]) < pd.Timestamp(test_cutoffs[0])
    # Cutoff index 5 (45 days before test cutoff index 6) must be purged; 0..4 remain.
    assert len(train_cutoffs) == 5
    assert pd.Timestamp(train_cutoffs[-1]) + pd.Timedelta(days=90) <= pd.Timestamp(
        test_cutoffs[0]
    )


def test_chronological_split_auto_cap() -> None:
    """Auto split enforces MIN_TEST_CUTOFFS=8 and MIN_TEST_POSITIVES=30 within the 40% cap."""
    # 25 cutoffs * 0.40 = 10 max test cutoffs; 3 positives each -> hits 30 positives at k=10 (ok).
    df_ok = _make_synthetic_dataset(n_cutoffs=25, step_days=90, positives_per_cutoff=3)
    train_df, test_df = chronological_split(
        df_ok,
        n_test_cutoffs="auto",
        window_days=90,
        min_test_positives=30,
    )
    assert test_df["cutoff"].nunique() == 10
    assert int(test_df["label"].sum()) == 30
    assert pd.Timestamp(train_df["cutoff"].max()) < pd.Timestamp(test_df["cutoff"].min())

    # 10 cutoffs -> 40% cap is 4 (< 8) -> split uses 4 cutoffs and reports status='insufficient'.
    df_small = _make_synthetic_dataset(n_cutoffs=10, step_days=90, positives_per_cutoff=2)
    unique_small = sorted(df_small["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    plan_small = resolve_holdout_plan(df_small, unique_small, "auto")
    assert plan_small["test_cutoffs"] == 4
    assert plan_small["status"] == "insufficient"
    _, capped_test = chronological_split(df_small, n_test_cutoffs="auto", window_days=90)
    assert capped_test["cutoff"].nunique() == 4


def test_resolve_auto_holdout_synthetic_lists() -> None:
    """Synthetic positives-per-cutoff lists choose expected k and flag insufficient when blocked."""
    # Final cutoff already has 39 positives (scrapy regression): must still require k >= 8.
    scrapy_like = [2] * 60 + [8, 8, 3, 5, 3, 14, 36, 23, 39]
    k, status = resolve_auto_holdout(scrapy_like)
    assert k == 8
    assert status == "ok"

    # Needs k=10 to hit 30 positives; 25 cutoffs has 40% cap=10 -> succeeds at k=10.
    k2, status2 = resolve_auto_holdout([3] * 25)
    assert (k2, status2) == (10, "ok")

    # 40% cap (cap=10 on 25 cutoffs) blocks MIN_TEST_POSITIVES=30 when total at cap is 20 -> insufficient.
    k3, status3 = resolve_auto_holdout([2] * 25)
    assert (k3, status3) == (10, "insufficient")

    # 40% cap (cap=6 on 15 cutoffs) blocks MIN_TEST_CUTOFFS=8 even with high positives -> insufficient.
    k4, status4 = resolve_auto_holdout([50] * 15)
    assert (k4, status4) == (6, "insufficient")


def test_one_class_cutoffs_count_in_test_but_not_valid_cutoffs() -> None:
    """Single-class test cutoffs count in test_cutoffs but are excluded from valid_cutoffs."""
    rng = np.random.default_rng(11)
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    rows: list[dict[str, object]] = []
    for c_idx in range(25):
        cutoff = (start + timedelta(days=c_idx * 90)).date().isoformat()
        is_zero_cutoff = c_idx in (21, 23)  # Two of the last 8 cutoffs have only class 0.
        for f_idx in range(10):
            row: dict[str, object] = {feat: float(rng.uniform(0.0, 5.0)) for feat in FEATURES}
            row["file_path"] = f"pkg/f{f_idx}.py"
            row["cutoff"] = cutoff
            row["has_functions"] = 1
            row["nloc"] = float(rng.integers(10, 200))
            row["churn_per_nloc"] = float(row["churn"]) / float(row["nloc"])
            label = 0 if is_zero_cutoff else (1 if f_idx < 5 else 0)
            row["label"] = label
            row["n_bugfix_commits"] = label
            rows.append(row)

    df = pd.DataFrame(rows)
    unique = sorted(df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    plan = resolve_holdout_plan(df, unique, "auto")
    assert plan["test_cutoffs"] == 8
    assert plan["valid_cutoffs"] == 6
    assert plan["test_positives"] == 30
    assert plan["status"] == "ok"

    train_df, test_df = chronological_split(df, n_test_cutoffs="auto", window_days=90)
    assert count_valid_cutoffs(test_df) == 6
    holdout_df = evaluate_holdout(train_df, test_df, holdout_status=str(plan["status"]))
    assert int(holdout_df["test_cutoffs"].iloc[0]) == 8
    assert int(holdout_df["valid_cutoffs"].iloc[0]) == 6
    assert str(holdout_df["status"].iloc[0]) == "ok"


def test_paired_lines_suppressed_when_valid_cutoffs_below_8() -> None:
    """Paired interval lines are replaced by insufficient (n=<valid_cutoffs>) when valid_cutoffs < 8."""
    comp = [
        {
            "model_a": "xgboost_mono",
            "model_b": "nloc_only",
            "mean_diff": 0.042,
            "ci_low": 0.010,
            "ci_high": 0.075,
            "excludes_zero": True,
            "n_cutoffs": 7,
        },
        {
            "model_a": "xgboost_mono",
            "model_b": "logistic_regression",
            "mean_diff": 0.021,
            "ci_low": -0.005,
            "ci_high": 0.048,
            "excludes_zero": False,
            "n_cutoffs": 8,
        },
    ]
    lines = _format_paired_comparison_lines(comp)
    assert lines[0] == "xgboost_mono vs nloc_only: insufficient (n=7)"
    assert "95% CI" in lines[1]


def test_train_label_col_strict_cli(tmp_path: Path) -> None:
    """train.py accepts --label-col label_strict and trains/evaluates on that target."""
    rng = np.random.default_rng(13)
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    rows: list[dict[str, object]] = []
    for c_idx in range(12):
        cutoff = (start + timedelta(days=c_idx * 90)).date().isoformat()
        for f_idx in range(8):
            row: dict[str, object] = {feat: float(rng.uniform(0.0, 5.0)) for feat in FEATURES}
            row["file_path"] = f"pkg/f{f_idx}.py"
            row["cutoff"] = cutoff
            row["has_functions"] = 1
            row["nloc"] = float(rng.integers(10, 200))
            row["churn_per_nloc"] = float(row["churn"]) / float(row["nloc"])
            row["label"] = 1 if f_idx < 4 else 0
            row["label_strict"] = 1 if f_idx < 2 else 0
            row["n_bugfix_commits"] = int(row["label"])
            rows.append(row)

    csv_path = tmp_path / "strict_ds.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    model_dir = tmp_path / "models"
    rc = train_main(
        [
            str(csv_path),
            "--name",
            "strict_test",
            "--label-col",
            "label_strict",
            "--test-cutoffs",
            "3",
            "--min-train-cutoffs",
            "6",
            "--model-dir",
            str(model_dir),
            "--save-model",
            "xgboost_small",
        ]
    )
    assert rc == 0
    assert (model_dir / "strict_test.json").is_file()


def test_split_integrity_check_random_data() -> None:
    """Mode B on random data yields mean AUC within 0.5 +/- 0.1 and PASS."""
    rng = np.random.default_rng(7)
    n_train, n_test = 120, 80
    train_df = pd.DataFrame(
        {"f1": rng.normal(size=n_train), "label": rng.integers(0, 2, size=n_train)}
    )
    test_df = pd.DataFrame(
        {"f1": rng.normal(size=n_test), "label": rng.integers(0, 2, size=n_test)}
    )
    res = split_integrity_check(
        train_df,
        test_df,
        lambda: LogisticRegression(random_state=0),
        ["f1"],
        n_seeds=30,
    )
    assert abs(res["mean"] - 0.5) <= 0.1
    assert res["status"] == "PASS"


def test_shuffled_label_check_separable_significant() -> None:
    """Mode A yields p_value < 0.05 and SIGNIFICANT on a separable multi-feature dataset."""
    rng = np.random.default_rng(11)
    n_train, n_test, n_features = 160, 80, 12
    feat_cols = [f"f{i}" for i in range(n_features)]

    X_train = rng.normal(size=(n_train, n_features))
    X_test = rng.normal(size=(n_test, n_features))
    # True boundary depends on the first 4 features with a clean margin around 0.
    score_train = X_train[:, :4].sum(axis=1)
    score_test = X_test[:, :4].sum(axis=1)
    y_train = (score_train > 0).astype(int)
    y_test = (score_test > 0).astype(int)
    # Push the true signal margin outward so real_auc is 1.0 while shuffled fits spread across noise.
    X_train[:, :4] += np.where(y_train[:, None] == 1, 1.5, -1.5)
    X_test[:, :4] += np.where(y_test[:, None] == 1, 1.5, -1.5)

    train_df = pd.DataFrame(X_train, columns=feat_cols)
    train_df["label"] = y_train
    test_df = pd.DataFrame(X_test, columns=feat_cols)
    test_df["label"] = y_test

    res = shuffled_label_check(
        train_df,
        test_df,
        lambda: LogisticRegression(random_state=0),
        feat_cols,
        n_seeds=30,
    )
    assert set(res.keys()) == {"mean", "sd", "max", "real_auc", "p_value", "status"}
    assert res["real_auc"] == pytest.approx(1.0)
    assert res["p_value"] < 0.05
    assert res["status"] == "SIGNIFICANT"


def test_sliding_window_cutoffs_no_overlap() -> None:
    """Sliding window caps at 24 cutoffs and never includes overlapping label windows."""
    start = datetime(2015, 1, 1, tzinfo=timezone.utc)
    # 35 cutoffs spaced 45 days apart with a 90-day label window.
    cutoffs = [(start + timedelta(days=i * 45)).date().isoformat() for i in range(35)]
    test_cutoff = cutoffs[-1]
    selected = select_sliding_train_cutoffs(
        cutoffs[:-1],
        test_cutoff,
        window_days=90,
        max_train_cutoffs=24,
    )
    assert len(selected) == 24
    # Cutoff at index -2 (45 days before test_cutoff) must be purged.
    assert cutoffs[-2] not in selected
    for c in selected:
        assert pd.Timestamp(c) + pd.Timedelta(days=90) <= pd.Timestamp(test_cutoff)


def test_train_cli_end_to_end_and_report(tmp_path: Path) -> None:
    """train.py CLI runs holdout, walk-forward, --save-model, --sanity, and --report."""
    rng = np.random.default_rng(123)
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    rows = []
    for c_idx in range(12):
        cutoff = (start + timedelta(days=c_idx * 90)).date().isoformat()
        for f_idx in range(10):
            row = {feat: float(rng.uniform(0, 10)) for feat in FEATURES}
            row["nloc"] = float(rng.integers(10, 200))
            row["file_path"] = f"pkg/f{f_idx}.py"
            row["cutoff"] = cutoff
            row["label"] = 1 if f_idx < 3 else 0
            row["n_bugfix_commits"] = row["label"]
            rows.append(row)

    csv_path = tmp_path / "synth dataset.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    model_dir = tmp_path / "models dir"
    report_path = tmp_path / "reports dir" / "results.md"

    rc = train_main(
        [
            str(csv_path),
            "--name",
            "synth",
            "--test-cutoffs",
            "3",
            "--min-train-cutoffs",
            "6",
            "--model-dir",
            str(model_dir),
            "--save-model",
            "xgboost_small",
            "--report",
            str(report_path),
            "--sanity",
        ]
    )
    assert rc == 0
    assert (model_dir / "synth.json").is_file()
    assert (model_dir / "synth_meta.json").is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "xgboost_small" in report_text
    assert "xgboost_sliding" in report_text
    assert "xgboost_mono" in report_text
    assert "xgboost_mono_no_age" in report_text
    assert "Paired Per-Cutoff ROC-AUC Comparisons" in report_text
    assert "xgboost_mono vs nloc_only" in report_text
    assert "xgboost_mono vs logistic_regression" in report_text
    assert "xgboost_mono vs xgboost_mono_no_age" in report_text
    assert "recall@20%LOC" in report_text
    assert "P@3" in report_text
    assert "Label config hash:" in report_text
    assert "Git commit:" in report_text
    assert "## Sanity checks" in report_text
    assert "Label-permutation null check (30 shuffles):" in report_text
    assert "Split integrity check (30 shuffles):" in report_text


def test_is_generated_data_rules() -> None:
    """is_generated_data flags unicode tables and large data files, keeping real modules."""
    assert is_generated_data("rich/_unicode_data/unicode17-0-0.py", 687, 0) is True
    assert is_generated_data("rich/_emoji_codes.py", 3610, 0) is True
    assert is_generated_data("rich/console.py", 1728, 116) is False


def test_drop_generated_filters_synthetic_frame() -> None:
    """drop_generated removes only generated data-table rows from a DataFrame."""
    df = pd.DataFrame(
        [
            {"file_path": "rich/_unicode_data/unicode17-0-0.py", "nloc": 687, "n_functions": 0},
            {"file_path": "rich/_emoji_codes.py", "nloc": 3610, "n_functions": 0},
            {"file_path": "rich/console.py", "nloc": 1728, "n_functions": 116},
            {"file_path": "rich/text.py", "nloc": 420, "n_functions": 28},
        ]
    )
    filtered = drop_generated(df)
    assert list(filtered["file_path"]) == ["rich/console.py", "rich/text.py"]


def test_xgboost_mono_non_decreasing_in_nloc() -> None:
    """Raising nloc alone never lowers predicted probability on a fitted xgboost_mono model."""
    from backend.ml.train import fit_xgb

    rng = np.random.default_rng(7)
    n_rows = 80
    train_df = pd.DataFrame({feat: rng.uniform(0.0, 10.0, size=n_rows) for feat in FEATURES})
    train_df["nloc"] = rng.integers(10, 500, size=n_rows).astype(float)
    # Deliberately mix non-monotone noise with strong nloc + max_ccn signal.
    logits = 0.015 * train_df["nloc"] + 0.2 * train_df["max_ccn"] + rng.normal(0.0, 2.0, size=n_rows)
    train_df["label"] = (logits > np.median(logits)).astype(int)

    model = fit_xgb(train_df, variant="xgboost_mono")

    nloc_grid = [5, 25, 50, 100, 200, 400, 800, 1500]
    probe = pd.DataFrame([{feat: 3.0 for feat in FEATURES} for _ in nloc_grid])
    probe["nloc"] = nloc_grid
    probs = model.predict_proba(probe[FEATURES])[:, 1]
    assert np.all(np.diff(probs) >= -1e-7)


def test_drop_features_and_default_model_selection() -> None:
    """resolve_active_features removes dropped names and save-rule honors 0.01 tolerance."""
    from backend.ml.train import resolve_active_features, select_default_model_variant

    reduced = resolve_active_features("file_age_days, churn_last_30d")
    assert "file_age_days" not in reduced
    assert "churn_last_30d" not in reduced
    assert len(reduced) == len(FEATURES) - 2

    with pytest.raises(ValueError, match="Unknown feature"):
        resolve_active_features("does_not_exist")

    keep_mono = pd.DataFrame(
        [
            {"model": "xgboost", "roc_auc": 0.720},
            {"model": "xgboost_mono", "roc_auc": 0.715},
        ]
    )
    variant, _ = select_default_model_variant(keep_mono)
    assert variant == "xgboost_mono"

    fallback_xgb = pd.DataFrame(
        [
            {"model": "xgboost", "roc_auc": 0.720},
            {"model": "xgboost_mono", "roc_auc": 0.700},
        ]
    )
    variant2, reason2 = select_default_model_variant(fallback_xgb)
    assert variant2 == "xgboost"
    assert "0.010" in reason2


def test_logistic_regression_handles_nan_no_function_features() -> None:
    """Logistic regression pipeline imputes NaN complexity features with missingness indicators."""
    from backend.ml.train import _fit_logistic_regression

    rng = np.random.default_rng(11)
    n_rows = 40
    df = pd.DataFrame({feat: rng.uniform(0.0, 10.0, size=n_rows) for feat in FEATURES})
    # Simulate 0-function rows cleanly with NaN complexity + has_functions == 0.
    zero_mask = np.arange(n_rows) % 4 == 0
    df["has_functions"] = np.where(zero_mask, 0, 1)
    df["n_functions"] = np.where(zero_mask, 0, 3)
    for col in (
        "avg_ccn",
        "max_ccn",
        "sum_ccn",
        "max_params",
        "max_function_nloc",
        "avg_function_nloc",
    ):
        df.loc[zero_mask, col] = np.nan
    df["label"] = (df["nloc"] > 5.0).astype(int)

    pipe = _fit_logistic_regression(df)
    probs = pipe.predict_proba(df[FEATURES])[:, 1]
    assert len(probs) == n_rows
    assert np.all(np.isfinite(probs))
