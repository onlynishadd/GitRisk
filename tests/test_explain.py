from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from backend.ml.explain import (
    compute_shap,
    explain_file,
    load_model,
    risky_functions,
)
from tests.test_features import _commit_file, _git_commit_at


def test_shap_additivity_matches_raw_margin(tmp_path: Path) -> None:
    """base_value + sum(SHAP) equals XGBoost raw margin predictions within 1e-3."""
    rng = np.random.default_rng(42)
    feature_names = ["churn", "max_ccn", "nloc", "prior_bugfixes"]
    X = pd.DataFrame(rng.uniform(0, 20, size=(40, len(feature_names))), columns=feature_names)
    y = ((X["churn"] + 2.0 * X["max_ccn"]) > 25.0).astype(int)

    model = XGBClassifier(
        n_estimators=25,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
    )
    model.fit(X, y)

    models_dir = tmp_path / "models dir"
    models_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(models_dir / "toy.json"))
    (models_dir / "toy_meta.json").write_text(
        json.dumps({"features": feature_names}),
        encoding="utf-8",
    )

    loaded_model, meta = load_model("toy", models_dir=models_dir)
    assert meta["features"] == feature_names

    explanation = compute_shap(loaded_model, X)
    reconstructed = np.asarray(explanation.base_values, dtype=float) + np.sum(
        np.asarray(explanation.values, dtype=float),
        axis=1,
    )
    raw_margin = loaded_model.predict(X, output_margin=True)
    assert np.allclose(reconstructed, raw_margin, atol=1e-3)


def test_explain_file_bounds_and_ordering() -> None:
    """explain_file returns at most k+1 reasons ordered by SHAP contribution."""
    feature_names = ["churn", "max_ccn", "nloc", "prior_bugfixes", "n_authors"]
    reference_df = pd.DataFrame(
        {
            "churn": [0, 10, 20, 100],
            "max_ccn": [1, 3, 5, 20],
            "nloc": [20, 50, 100, 300],
            "prior_bugfixes": [0, 0, 1, 5],
            "n_authors": [1, 2, 3, 10],
        }
    )
    feature_row = pd.Series(
        {"churn": 80, "max_ccn": 15, "nloc": 250, "prior_bugfixes": 4, "n_authors": 8}
    )
    shap_row = np.array([0.8, 0.3, 0.5, 0.1, -0.4])

    reasons = explain_file(shap_row, feature_row, feature_names, reference_df, k=3)
    assert len(reasons) <= 4
    assert [r.feature for r in reasons] == ["churn", "nloc", "max_ccn", "n_authors"]
    assert [r.direction for r in reasons] == ["increases", "increases", "increases", "decreases"]
    assert "higher than 75% of files" in reasons[0].text


def test_risky_functions_ranks_complex_first(tmp_path: Path) -> None:
    """risky_functions analyzes committed code and puts the highest-CCN function first."""
    repo = tmp_path / "repo with spaces"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2023-01-01T10:00:00+00:00", "Setup", "s@example.com")

    code = (
        "def simple_fn(x):\n"
        "    return x + 1\n\n"
        "def complex_fn(a, b, c, d, e, f):\n"
        "    total = 0\n"
        "    for i in range(a):\n"
        "        if i % 2 == 0 and b > 0:\n"
        "            if c > 1 or d > 2:\n"
        "                total += 1\n"
        "            elif e > 3 and f > 4:\n"
        "                total += 2\n"
        "        elif i % 3 == 0:\n"
        "            if b < 0 or c < 0:\n"
        "                total -= 1\n"
        "            elif d < 0 or e < 0:\n"
        "                total -= 2\n"
        "    return total\n"
    )
    _commit_file(
        repo,
        "pkg/mod.py",
        code,
        "Add complex module",
        "2023-01-05T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    from backend.pipeline.ingest import run_git

    commit_hash = run_git(["rev-parse", "HEAD"], cwd=repo)
    funcs = risky_functions(repo, commit_hash, "pkg/mod.py", top_n=5)
    assert len(funcs) == 2
    assert funcs[0].name == "complex_fn"
    assert funcs[0].ccn > funcs[1].ccn
    assert f"high_ccn>10" in funcs[0].flags
    assert f"many_params>5" in funcs[0].flags


def test_explain_file_sentinel_and_skips_constant_features() -> None:
    """Sentinel 180 uses lookback wording and constant reference features are skipped."""
    feature_names = [
        "n_commits",  # tied across all reference files -> must be skipped
        "days_since_last_bugfix",
        "days_since_last_change",
        "churn",
        "n_authors",
        "nloc",
    ]
    reference_df = pd.DataFrame(
        {
            "n_commits": [0, 0, 0, 0],
            "days_since_last_bugfix": [10, 40, 180, 180],
            "days_since_last_change": [5, 20, 180, 180],
            "churn": [0, 10, 30, 80],
            "n_authors": [1, 2, 3, 5],
            "nloc": [20, 50, 100, 200],
        }
    )
    feature_row = pd.Series(
        {
            "n_commits": 0,
            "days_since_last_bugfix": 180,
            "days_since_last_change": 180,
            "churn": 80,
            "n_authors": 5,
            "nloc": 20,
        }
    )
    shap_row = np.array([0.9, 0.7, 0.5, 0.4, 0.2, -0.3])

    reasons = explain_file(shap_row, feature_row, feature_names, reference_df, k=3)
    assert len(reasons) <= 4
    returned_features = [r.feature for r in reasons]
    assert "n_commits" not in returned_features
    assert returned_features == [
        "days_since_last_bugfix",
        "days_since_last_change",
        "churn",
        "nloc",
    ]
    assert "no bug fix in the lookback window" in reasons[0].text
    assert "180 days ago" not in reasons[0].text
    assert "no changes in the lookback window" in reasons[1].text


def test_feature_phrases_cover_all_model_features() -> None:
    """Every feature in train.FEATURES has a human phrase template in FEATURE_PHRASES."""
    from backend.ml.explain import FEATURE_PHRASES
    from backend.ml.train import FEATURES

    missing = set(FEATURES) - set(FEATURE_PHRASES)
    assert not missing, f"Missing FEATURE_PHRASES entries: {sorted(missing)}"


def test_explain_file_skips_nan_features() -> None:
    """explain_file skips any feature whose value is NaN and never emits NaN reasons."""
    feature_names = ["avg_function_nloc", "max_ccn", "nloc", "churn", "sum_ccn"]
    reference_df = pd.DataFrame(
        {
            "avg_function_nloc": [np.nan, 10.0, 20.0, 30.0],
            "max_ccn": [np.nan, 2.0, 4.0, 8.0],
            "nloc": [40.0, 50.0, 100.0, 200.0],
            "churn": [5.0, 10.0, 20.0, 50.0],
            "sum_ccn": [np.nan, 5.0, 10.0, 25.0],
        }
    )
    feature_row = pd.Series(
        {
            "avg_function_nloc": np.nan,
            "max_ccn": np.nan,
            "nloc": 180.0,
            "churn": 40.0,
            "sum_ccn": np.nan,
        }
    )
    shap_row = np.array([0.9, 0.7, 0.5, -0.4, -0.8])

    reasons = explain_file(shap_row, feature_row, feature_names, reference_df, k=3)
    returned_features = [r.feature for r in reasons]
    assert "avg_function_nloc" not in returned_features
    assert "max_ccn" not in returned_features
    assert "sum_ccn" not in returned_features
    assert returned_features == ["nloc", "churn"]
    assert all("nan" not in r.text.lower() and "missing" not in r.text.lower() for r in reasons)
