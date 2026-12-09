from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.ml.pooled import (
    _format_paired_line,
    diagnose_holdout,
    evaluate_leave_one_repo_out,
    main as pooled_main,
    select_pooled_final_features,
    split_leave_one_repo_out,
)
from backend.ml.train import FEATURES


def _make_synthetic_pooled_df(seed: int = 17) -> pd.DataFrame:
    """Create a synthetic 3-repo DataFrame: alpha & beta ok (22 cutoffs), gamma insufficient (12 cutoffs)."""
    rng = np.random.default_rng(seed)
    rows = []
    specs = (("alpha", 22, 4), ("beta", 22, 4), ("gamma", 12, 3))
    for repo_name, n_cutoffs, n_pos in specs:
        start = datetime(2018, 1, 1, tzinfo=timezone.utc)
        for c_idx in range(n_cutoffs):
            cutoff = (start + timedelta(days=c_idx * 90)).date().isoformat()
            for f_idx in range(8):
                row = {feat: float(rng.uniform(0.0, 10.0)) for feat in FEATURES}
                row["repo"] = repo_name
                row["file_path"] = f"{repo_name}/mod_{f_idx}.py"
                row["cutoff"] = cutoff
                row["has_functions"] = 1
                row["nloc"] = float(rng.integers(20, 400))
                row["churn_per_nloc"] = row["churn"] / row["nloc"]
                row["label"] = 1 if (f_idx < n_pos) else 0
                row["n_bugfix_commits"] = row["label"]
                rows.append(row)
    return pd.DataFrame(rows)


def test_loro_split_strict_temporal_and_repo_isolation() -> None:
    """LORO split never includes held-out repo or >= first_test_cutoff rows in train_pooled."""
    df = _make_synthetic_pooled_df()
    # Add an explicit post-test-cutoff future row in another repo that must be excluded.
    split = split_leave_one_repo_out(df, held_out_repo="alpha", window_days=90)
    first_test_dt = pd.Timestamp(split.first_test_cutoff)

    assert set(split.test_df["repo"]) == {"alpha"}
    assert (pd.to_datetime(split.test_df["cutoff"]) >= first_test_dt).all()

    # pooled train set: no held-out repo AND strictly earlier than first_test_cutoff.
    assert "alpha" not in set(split.train_pooled["repo"])
    assert (pd.to_datetime(split.train_pooled["cutoff"]) < first_test_dt).all()

    # per-repo own train set: only held-out repo AND strictly purged before first_test_cutoff.
    assert set(split.train_own["repo"]) == {"alpha"}
    assert (pd.to_datetime(split.train_own["cutoff"]) <= first_test_dt - pd.Timedelta(days=90)).all()

    # pooled + own history: every row strictly before first_test_cutoff, and any alpha row is pre-test.
    assert (pd.to_datetime(split.train_pooled_own["cutoff"]) < first_test_dt).all()
    own_in_combined = split.train_pooled_own[split.train_pooled_own["repo"] == "alpha"]
    assert (pd.to_datetime(own_in_combined["cutoff"]) < first_test_dt).all()


def test_select_pooled_final_features_drops_age_unless_significant_loss() -> None:
    """file_age_days is dropped unless dropping loses > 0.01 macro AUC with CI excluding 0."""
    macro_small_loss = pd.DataFrame(
        [
            {"model": "pooled_xgboost", "macro_roc_auc": 0.750},
            {"model": "pooled_xgboost_no_age", "macro_roc_auc": 0.745},
        ]
    )
    paired_sig = [
        {
            "model_a": "pooled_xgboost_no_age",
            "model_b": "pooled_xgboost",
            "excludes_zero": True,
        }
    ]
    feats_drop, _ = select_pooled_final_features(macro_small_loss, paired_sig)
    assert "file_age_days" not in feats_drop

    macro_large_loss = pd.DataFrame(
        [
            {"model": "pooled_xgboost", "macro_roc_auc": 0.780},
            {"model": "pooled_xgboost_no_age", "macro_roc_auc": 0.750},
        ]
    )
    feats_keep, _ = select_pooled_final_features(macro_large_loss, paired_sig)
    assert "file_age_days" in feats_keep


def test_pooled_cli_end_to_end_report_and_save(tmp_path: Path) -> None:
    """pooled.py runs LORO across repos, writes report, and saves pooled artifacts."""
    df = _make_synthetic_pooled_df()
    csv_path = tmp_path / "pooled.csv"
    df.to_csv(csv_path, index=False)

    report_path = tmp_path / "results_pooled.md"
    model_dir = tmp_path / "models"

    rc = pooled_main(
        [
            str(csv_path),
            "--n-bootstraps",
            "50",
            "--report",
            str(report_path),
            "--save",
            "--model-dir",
            str(model_dir),
            "--name",
            "pooled_test",
        ]
    )
    assert rc == 0
    assert (model_dir / "pooled_test.json").is_file()
    meta = json.loads((model_dir / "pooled_test_meta.json").read_text(encoding="utf-8"))
    assert len(meta["repos"]) == 3

    report_text = report_path.read_text(encoding="utf-8")
    assert "Macro-Average Summary Across Held-Out Repos (status=ok only, n=2)" in report_text
    assert "Macro-Average Summary Across All Held-Out Repos (including insufficient, n=3)" in report_text
    assert "test_cutoffs" in report_text
    assert "valid_cutoffs" in report_text
    assert "test_positives" in report_text
    assert "insufficient" in report_text
    assert "pooled xgboost vs nloc_only" in report_text
    assert "interval excludes 0?" in report_text
    # gamma only has 12 cutoffs (4 test_cutoffs < 8) so its per-repo paired lines are suppressed.
    assert "pooled xgboost vs nloc_only: insufficient (n=4)" in report_text
    assert "churn_density" in report_text


def test_pooled_diagnose_holdout_and_paired_suppression() -> None:
    """diagnose_holdout summarizes counts/drops/cause and _format_paired_line suppresses valid_cutoffs < 8."""
    df = _make_synthetic_pooled_df()
    diag_gamma = diagnose_holdout(df, "gamma")
    assert diag_gamma["total_cutoffs"] == 12
    assert diag_gamma["max_cutoffs_cap"] == 4
    assert diag_gamma["status"] == "insufficient"
    assert diag_gamma["selected_test_cutoffs"] == 4
    assert diag_gamma["valid_cutoffs"] == 4

    suppressed = _format_paired_line(
        {
            "label": "pooled xgboost vs nloc_only",
            "n_cutoffs": 7,
            "valid_cutoffs": 7,
            "mean_diff": 0.05,
            "ci_low": 0.01,
            "ci_high": 0.09,
            "excludes_zero": True,
        }
    )
    assert suppressed == "pooled xgboost vs nloc_only: insufficient (n=7)"


def test_strict_retest_evaluates_ok_repos_and_flags_insufficient(tmp_path: Path) -> None:
    """run_strict_retest supports label_strict, runs conditions A & B, and filters insufficient repos."""
    from backend.ml.pooled import run_strict_retest

    df = _make_synthetic_pooled_df()
    # Set label_strict on alpha/beta so >=30 positives in 8 test cutoffs, and sparse on gamma.
    df["label_strict"] = df["label"]
    df.loc[df["repo"] == "gamma", "label_strict"] = 0
    res = run_strict_retest(df, n_bootstraps=20)
    assert res["ok_repos"] == ["alpha", "beta"]
    assert set(res["conditions"]) == {"A_strict_to_strict", "B_broad_to_strict"}
    assert len(res["conditions"]["A_strict_to_strict"]["paired"]) == 2


def test_strict_walkforward_gate_label_col_and_no_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """strict-walkforward enforces >=30 strict pos & >=8 valid cutoffs, honors train/test label cols, and never leaks test rows."""
    import backend.ml.pooled as pooled_mod

    df = _make_synthetic_pooled_df()
    # alpha has 22 cutoffs (14 WF test cutoffs * 4 pos = 56 strict pos, 14 valid cutoffs) -> ok.
    # beta has broad label=1..4, but label_strict only in 4 WF cutoffs -> valid_cutoffs=4 -> insufficient.
    # gamma has 12 cutoffs (4 WF test cutoffs * 3 = 12 < 30 strict pos) -> insufficient.
    df["label_strict"] = 0
    alpha_mask = df["repo"] == "alpha"
    df.loc[alpha_mask, "label_strict"] = df.loc[alpha_mask, "label"]

    beta_cuts = sorted(df.loc[df["repo"] == "beta", "cutoff"].unique())
    beta_wf_keep = set(beta_cuts[8:12])  # Only 4 valid WF cutoffs.
    df.loc[(df["repo"] == "beta") & (df["cutoff"].isin(beta_wf_keep)), "label_strict"] = df.loc[
        (df["repo"] == "beta") & (df["cutoff"].isin(beta_wf_keep)), "label"
    ]
    df.loc[df["repo"] == "gamma", "label_strict"] = df.loc[df["repo"] == "gamma", "label"]

    # Make broad label on alpha slightly narrower/different (invert half of class 1 -> 0 in broad label)
    # and verify Condition A trains on label_strict while Condition B trains on broad label.
    df.loc[alpha_mask & (df["file_path"].str.endswith("_0.py")), "label"] = 0

    observed_folds: list[tuple[float, float]] = []
    orig_scorer = pooled_mod._score_strict_per_repo_models

    def _spy_scorer(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        seed: int = 42,
        models: object = (),
    ) -> dict[str, np.ndarray]:
        train_cuts = set(train_df["cutoff"].astype(str))
        test_cuts = set(test_df["cutoff"].astype(str))
        assert train_cuts.isdisjoint(test_cuts)
        assert pd.to_datetime(train_df["cutoff"]).max() < pd.to_datetime(test_df["cutoff"]).min()
        assert (test_df["label"] == test_df["label_strict"]).all()
        observed_folds.append((float(train_df["label"].mean()), float(test_df["label"].mean())))
        return orig_scorer(train_df=train_df, test_df=test_df, seed=seed, models=models)  # type: ignore[arg-type]

    monkeypatch.setattr(pooled_mod, "_score_strict_per_repo_models", _spy_scorer)

    res = pooled_mod.run_strict_walkforward(df, n_bootstraps=20)
    status_by_repo = res["status_table"].set_index("repo")
    assert status_by_repo.loc["alpha", "status"] == "ok"
    assert status_by_repo.loc["beta", "status"] == "insufficient"
    assert status_by_repo.loc["gamma", "status"] == "insufficient"
    assert res["ok_repos"] == ["alpha"]

    n_folds = len(observed_folds) // 2
    assert n_folds == 14
    cond_a_means = [m for m, _ in observed_folds[:n_folds]]
    cond_b_means = [m for m, _ in observed_folds[n_folds:]]
    # alpha has 4/8=0.50 positive rate on label_strict vs 3/8=0.375 on broad label.
    assert np.mean(cond_a_means) > np.mean(cond_b_means)
    assert len(res["conditions"]["A_strict_to_strict"]["paired"]) == 2
    assert len(res["conditions"]["B_broad_to_strict"]["paired"]) == 2


def test_fast_roc_and_pr_auc_match_sklearn_with_ties() -> None:
    """Vectorized ROC-AUC and PR-AUC helpers match sklearn to 1e-12 even with tied scores."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from backend.ml.pooled import _fast_pr_auc, _fast_roc_auc_batch

    y = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 1])
    scores = np.array(
        [
            [0.9, 0.9, 0.5, 0.5, 0.5, 0.2, 0.1, 0.8, 0.1, 0.4],
            [10.0, 2.0, 10.0, 1.0, 5.0, 5.0, 0.0, 3.0, 2.0, 8.0],
        ]
    )
    fast_aucs = _fast_roc_auc_batch(y, scores)
    for idx in range(scores.shape[0]):
        assert fast_aucs[idx] == pytest.approx(roc_auc_score(y, scores[idx]), abs=1e-12)
        assert _fast_pr_auc(y, scores[idx]) == pytest.approx(
            average_precision_score(y, scores[idx]), abs=1e-12
        )
