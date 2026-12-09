from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import backend.ml.backtest as backtest_mod
from backend.ml.backtest import (
    JIT_FEATURES,
    SCORER_NAMES,
    V2_BASELINES,
    _block_bootstrap_summary,
    attach_v2_baseline_scores,
    build_commit_eval_data,
    compute_commit_outcome,
    compute_level_analysis,
    compute_touched_files_churn_90d_map,
    decide_ship_rule,
    decide_ship_rule_v2,
    shuffled_outcome_sanity_check,
)
from backend.ml.train import FEATURES
from backend.pipeline.dataset import build_dataset, make_cutoffs
from backend.pipeline.mine import build_commit_table
from tests.test_features import _commit_file, _git_commit_at


def _build_synthetic_git_history(
    repo_path: Path,
    extra_future_commit: bool = False,
) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """Create a multi-year temp git repo with bugfix and non-bugfix commits for backtest tests."""
    repo_path.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo_path, ["init"], "2021-01-01T10:00:00+00:00", "Setup", "setup@example.com")

    base = datetime(2021, 2, 1, 10, 0, tzinfo=timezone.utc)
    # Create 22 steps * 45 days (~2.7 years) so >=10 cutoffs exist for walk-forward file models & JIT.
    for step in range(22):
        dt = base + timedelta(days=step * 45)
        is_bf = step % 3 == 1
        fname = "pkg/core.py" if step % 2 == 0 else "pkg/helper.py"
        msg = f"Fix bug step {step}" if is_bf else f"Update module step {step}"
        author = ("Alice", "alice@example.com") if step % 2 == 0 else ("Bob", "bob@example.com")
        body = "\n".join(
            [
                f"def fn_{step}(x):",
                f"    val = x + {step}",
                "    if val > 5:",
                "        return val * 2",
                "    return val",
            ]
        )
        _commit_file(repo_path, fname, body, msg, dt.isoformat(), author[0], author[1])

    if extra_future_commit:
        late_dt = base + timedelta(days=23 * 45)
        _commit_file(
            repo_path,
            "pkg/core.py",
            "def fn_late(x):\n    return x - 1\n",
            "Fix regression in late commit",
            late_dt.isoformat(),
            "Alice",
            "alice@example.com",
        )

    cutoffs = make_cutoffs(
        first_date=base,
        last_date=base + timedelta(days=21 * 45),
        lookback_days=180,
        window_days=90,
        step_days=90,
    )
    ds_df = build_dataset(repo_path, cutoffs=cutoffs, lookback_days=180, window_days=90)
    commits_df = build_commit_table(repo_path)
    return repo_path, commits_df, ds_df


def test_outcome_excludes_commit_itself() -> None:
    """y=0 if only the commit itself (or a commit >90d later) is a bugfix; y=1 within (0, 90d]."""
    t0 = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    events = {
        "pkg/a.py": [
            (t0, "commit_self"),
            (t0 + timedelta(days=91), "commit_too_late"),
        ]
    }
    assert compute_commit_outcome("commit_self", t0, ["pkg/a.py"], events, window_days=90) == 0

    events_hit = {
        "pkg/a.py": [
            (t0, "commit_self"),
            (t0 + timedelta(days=15), "commit_later_fix"),
        ]
    }
    assert compute_commit_outcome("commit_self", t0, ["pkg/a.py"], events_hit, window_days=90) == 1


def test_adding_later_commit_changes_no_earlier_features(tmp_path: Path) -> None:
    """Adding commits in the future must leave every earlier commit's JIT features unchanged."""
    repo_a, commits_a, ds_a = _build_synthetic_git_history(tmp_path / "repo_a", extra_future_commit=False)
    all_a, _, _ = build_commit_eval_data(
        repo_name="t",
        repo_path=repo_a,
        commits_df=commits_a,
        dataset_df=ds_a,
        min_train_cutoffs=4,
        include_phase8=False,
    )
    assert not all_a.empty

    repo_b, commits_b, ds_b = _build_synthetic_git_history(tmp_path / "repo_b", extra_future_commit=True)
    all_b, _, _ = build_commit_eval_data(
        repo_name="t",
        repo_path=repo_b,
        commits_df=commits_b,
        dataset_df=ds_b,
        min_train_cutoffs=4,
        include_phase8=False,
    )

    # Compare every commit strictly earlier than the 90-day pre-tail boundary of repo_a.
    shared_hashes = set(all_a["commit_hash"]) & set(all_b["commit_hash"])
    assert len(shared_hashes) >= 5
    cmp_a = all_a[all_a["commit_hash"].isin(shared_hashes)].set_index("commit_hash").sort_index()
    cmp_b = all_b[all_b["commit_hash"].isin(shared_hashes)].set_index("commit_hash").sort_index()

    for col in JIT_FEATURES:
        if col in ("file_model_max", "file_model_mean"):
            # Even walk-forward file model predictions at shared historical cutoffs stay identical.
            assert np.allclose(cmp_a[col].fillna(-1.0), cmp_b[col].fillna(-1.0), atol=1e-6)
        else:
            assert np.allclose(cmp_a[col].fillna(-999.0), cmp_b[col].fillna(-999.0), atol=1e-9), f"Feature {col} changed!"


def test_file_model_cutoff_and_jit_window_never_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File model cutoff <= commit date, and JIT train outcome windows end strictly before test period."""
    repo_path, commits_df, ds_df = _build_synthetic_git_history(tmp_path / "repo_leak", extra_future_commit=True)

    jit_train_checks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    orig_fit = backtest_mod.fit_xgb

    def _spy_fit(train_df: pd.DataFrame, variant: str = "xgboost_small", feature_names: list[str] | None = None):
        if feature_names == JIT_FEATURES:
            max_outcome_end = pd.to_datetime(train_df["commit_date"], utc=True).max() + pd.Timedelta(days=90)
            jit_train_checks.append((max_outcome_end, pd.to_datetime(train_df["commit_date"], utc=True).max()))
        return orig_fit(train_df, variant=variant, feature_names=feature_names)

    monkeypatch.setattr(backtest_mod, "fit_xgb", _spy_fit)

    _, eval_df, _ = build_commit_eval_data(
        repo_name="t",
        repo_path=repo_path,
        commits_df=commits_df,
        dataset_df=ds_df,
        min_train_cutoffs=4,
        include_phase8=True,
    )
    assert not eval_df.empty
    eval_dates = pd.to_datetime(eval_df["commit_date"], utc=True)
    model_cutoffs = pd.to_datetime(eval_df["model_cutoff"], utc=True)
    train_max_cutoffs = pd.to_datetime(eval_df["train_max_cutoff"], utc=True)

    assert (model_cutoffs <= eval_dates).all()
    assert (train_max_cutoffs <= model_cutoffs - pd.Timedelta(days=90)).all()

    for _, row in eval_df.iterrows():
        if row["jit_train_max_outcome_end"]:
            end_dt = pd.Timestamp(row["jit_train_max_outcome_end"])
            assert end_dt < pd.Timestamp(row["model_cutoff"], tz="UTC") if pd.Timestamp(row["model_cutoff"]).tzinfo is None else end_dt < pd.Timestamp(row["model_cutoff"])


def test_shuffled_outcome_run_30_seeds_within_half_plus_minus_point_one() -> None:
    """Shuffling commit outcomes across 30 seeds yields mean ROC-AUC in 0.5 +/- 0.1."""
    rng = np.random.default_rng(21)
    n_rows = 240
    start = datetime(2022, 1, 1, tzinfo=timezone.utc)
    data: dict[str, object] = {
        "commit_date": [(start + timedelta(days=i * 3)).isoformat() for i in range(n_rows)],
        "y": rng.integers(0, 2, size=n_rows),
    }
    for feat in JIT_FEATURES:
        data[feat] = rng.uniform(0.0, 10.0, size=n_rows)

    res = shuffled_outcome_sanity_check(pd.DataFrame(data), n_seeds=30)
    assert res["status"] == "PASS"
    assert 0.40 <= res["mean_auc"] <= 0.60


def test_block_bootstrap_and_ship_rule() -> None:
    """Ship rule picks validated only when a model scorer beats size_baseline with ci_low > 0."""
    # 1. Heuristic fallback when no model beats size_baseline cleanly.
    paired_fail = [
        {"scorer": "files_baseline", "mean_diff": -0.05, "ci_low": -0.10, "ci_high": 0.01, "excludes_zero_above": False},
        {"scorer": "jit", "mean_diff": 0.02, "ci_low": -0.01, "ci_high": 0.05, "excludes_zero_above": False},
    ]
    assert decide_ship_rule(paired_fail) == ("size_baseline", "heuristic")

    # 2. Validated only when ci_low > 0 for a model-based scorer (not files_baseline).
    paired_pass = [
        {"scorer": "files_baseline", "mean_diff": 0.10, "ci_low": 0.05, "ci_high": 0.15, "excludes_zero_above": True},
        {"scorer": "jit", "mean_diff": 0.06, "ci_low": 0.02, "ci_high": 0.10, "excludes_zero_above": True},
    ]
    assert decide_ship_rule(paired_pass) == ("jit", "validated")

    # Verify block bootstrap summary produces all SCORER_NAMES cleanly.
    rng = np.random.default_rng(9)
    n = 120
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    df = pd.DataFrame(
        {
            "repo": ["r"] * n,
            "commit_date": [(start + timedelta(days=i * 3)).isoformat() for i in range(n)],
            "y": rng.integers(0, 2, size=n),
            **{f"score_{sc}": rng.uniform(0.0, 1.0, size=n) for sc in SCORER_NAMES},
        }
    )
    sum_df, paired = _block_bootstrap_summary(df, n_boot=50, seed=0)
    assert list(sum_df["scorer"]) == list(SCORER_NAMES)
    assert len(paired) == len(SCORER_NAMES) - 1


def test_v2_baselines_ship_rule_v2_and_level_analysis() -> None:
    """Verify B1..B5 construction, three-tier Ship Rule v2, and level analysis quantiles."""
    t0 = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    commits_df = pd.DataFrame(
        [
            {
                "commit_hash": "c1",
                "commit_date": t0.isoformat(),
                "file_path": "pkg/a.py",
                "old_path": None,
                "added": 10,
                "deleted": 5,
                "is_mass_commit": False,
            },
            {
                "commit_hash": "c2",
                "commit_date": (t0 + timedelta(days=30)).isoformat(),
                "file_path": "pkg/a.py",
                "old_path": None,
                "added": 4,
                "deleted": 1,
                "is_mass_commit": False,
            },
            {
                "commit_hash": "c3_future",
                "commit_date": (t0 + timedelta(days=40)).isoformat(),
                "file_path": "pkg/a.py",
                "old_path": None,
                "added": 100,
                "deleted": 50,
                "is_mass_commit": False,
            },
        ]
    )
    churn_map = compute_touched_files_churn_90d_map(commits_df, window_days=90)
    assert churn_map["c1"] == 0
    assert churn_map["c2"] == 15  # strictly pre-c2, excludes c3_future

    eval_in = pd.DataFrame(
        [
            {
                "commit_hash": "c2",
                "commit_date": (t0 + timedelta(days=30)).isoformat(),
                "max_file_nloc": 50.0,
                "max_file_ccn": 7.0,
                "touched_files_prior_bugfixes": 2,
                "author_prior_commits": 12,
                "y": 1,
            }
        ]
    )
    eval_out, modified = attach_v2_baseline_scores(eval_in, commits_df=commits_df)
    assert modified is True
    assert eval_out.loc[0, "churn_touched_files_90d"] == 15
    assert eval_out.loc[0, "score_churn_touched_files_90d"] == 15.0
    assert eval_out.loc[0, "score_author_experience"] == -12.0
    assert eval_out.loc[0, "score_max_file_nloc"] == 50.0
    assert eval_out.loc[0, "score_max_file_ccn"] == 7.0
    assert eval_out.loc[0, "score_touched_files_prior_bugfixes"] == 2.0

    # Ship Rule v2 checks: validated -> partially validated -> heuristic.
    summary_stub = [
        {"scorer": "jit", "roc_auc": 0.75},
        {"scorer": "phase8", "roc_auc": 0.68},
        {"scorer": "file_model_max", "roc_auc": 0.70},
        {"scorer": "file_model_mean", "roc_auc": 0.65},
    ]
    all_pass = [
        {"scorer": "jit", "baseline": b, "excludes_zero_above": True}
        for b in V2_BASELINES
    ]
    assert decide_ship_rule_v2(all_pass, summary_stub) == ("jit", "validated", [])

    partial = [
        {
            "scorer": "jit",
            "baseline": b,
            "excludes_zero_above": b not in {"max_file_nloc", "churn_touched_files_90d"},
        }
        for b in V2_BASELINES
    ]
    assert decide_ship_rule_v2(partial, summary_stub) == (
        "jit",
        "partially validated",
        ["max_file_nloc", "churn_touched_files_90d"],
    )

    fail_s0 = [{"scorer": "jit", "baseline": b, "excludes_zero_above": False} for b in V2_BASELINES]
    assert decide_ship_rule_v2(fail_s0, summary_stub) == ("size_baseline", "heuristic", list(V2_BASELINES))

    # Level analysis assigns High/Medium/Low by repo percentiles and computes High/Low ratio.
    scores = np.arange(1, 101, dtype=float)
    ys = np.where(scores >= 90, 1, 0)
    level_df = pd.DataFrame(
        {
            "repo": ["r1"] * 100,
            "commit_date": [(t0 + timedelta(days=i)).isoformat() for i in range(100)],
            "score_jit": scores,
            "y": ys,
        }
    )
    lvl_res, ref_dists = compute_level_analysis({"r1": level_df}, ok_repos=["r1"], scorer="jit", n_boot=40, seed=0)
    assert lvl_res["pooled"]["counts"]["High"] == 11
    assert lvl_res["pooled"]["counts"]["Medium"] == 20
    assert lvl_res["pooled"]["counts"]["Low"] == 69
    assert lvl_res["pooled"]["rates"]["High"]["rate"] == 1.0
    assert lvl_res["pooled"]["rates"]["Low"]["rate"] == 0.0
    assert ref_dists["r1"]["n_commits"] == 100
