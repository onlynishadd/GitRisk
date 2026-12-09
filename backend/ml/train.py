from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import subprocess
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from backend.ml.evaluate import (
    drop_generated,
    evaluate_cutoff_ranking,
    evaluate_scores,
    format_dropped_generated_summary,
    paired_bootstrap_diff,
)
from backend.ml.report_schema import (
    build_standard_report_payload,
    direction_label,
    resolve_results_json_path,
    write_standard_report_json,
)
from backend.pipeline.dataset import label_config_hash

logger = logging.getLogger(__name__)

FEATURES: list[str] = [
    "n_commits",
    "n_authors",
    "lines_added",
    "lines_deleted",
    "churn",
    "avg_commit_size",
    "days_since_last_change",
    "commits_last_30d",
    "churn_last_30d",
    "top_author_share",
    "n_authors_last_90d",
    "churn_last_90d",
    "n_cochanged_files",
    "churn_per_nloc",
    "recent_churn_share",
    "churn_trend",
    "bugfix_commit_ratio",
    "file_age_days",
    "prior_bugfixes",
    "bugfixes_last_90d",
    "days_since_last_bugfix",
    "nloc",
    "n_functions",
    "has_functions",
    "avg_ccn",
    "max_ccn",
    "sum_ccn",
    "max_params",
    "max_function_nloc",
    "avg_function_nloc",
]

EXCLUDED: list[str] = ["file_path", "cutoff", "label", "n_bugfix_commits"]

# Fail immediately at import time if a target/leakage column ever enters FEATURES.
assert not (set(FEATURES) & set(EXCLUDED)), (
    f"Excluded columns present in FEATURES: {sorted(set(FEATURES) & set(EXCLUDED))}"
)

MODEL_ORDER: list[str] = [
    "random",
    "churn_only",
    "max_ccn_only",
    "nloc_only",
    "prior_bugfixes",
    "logistic_regression",
    "xgboost",
    "xgboost_small",
    "xgboost_small_no_age",
    "xgboost_sliding",
    "xgboost_mono",
    "xgboost_mono_no_age",
]

# Features constrained to monotonically non-decreasing defect probability in xgboost_mono.
INCREASING: frozenset[str] = frozenset(
    {
        "n_commits",
        "n_authors",
        "n_authors_last_90d",
        "lines_added",
        "lines_deleted",
        "churn",
        "avg_commit_size",
        "commits_last_30d",
        "churn_last_30d",
        "churn_last_90d",
        "n_cochanged_files",
        "churn_per_nloc",
        "bugfix_commit_ratio",
        "prior_bugfixes",
        "bugfixes_last_90d",
        "nloc",
        "n_functions",
        "avg_ccn",
        "max_ccn",
        "sum_ccn",
        "max_params",
        "max_function_nloc",
        "avg_function_nloc",
    }
)

SLIDING_MAX_CUTOFFS: int = 24
MIN_TEST_CUTOFFS: int = 8
MIN_TEST_POSITIVES: int = 30
MAX_TEST_FRACTION: float = 0.40

PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("xgboost_mono", "nloc_only"),
    ("xgboost_mono", "logistic_regression"),
    ("xgboost_mono", "xgboost_mono_no_age"),
    ("xgboost_mono", "random"),
    ("xgboost_small_no_age", "nloc_only"),
    ("xgboost_small_no_age", "random"),
)


def resolve_active_features(drop_features: str | Sequence[str] | None = None) -> list[str]:
    """Return ordered model features after removing any requested dropped feature names."""
    if not drop_features:
        return list(FEATURES)
    if isinstance(drop_features, str):
        dropped = {part.strip() for part in drop_features.split(",") if part.strip()}
    else:
        dropped = {str(part).strip() for part in drop_features if str(part).strip()}
    unknown = dropped - set(FEATURES)
    if unknown:
        raise ValueError(f"Unknown feature name(s) in --drop-features: {sorted(unknown)}")
    active = [feat for feat in FEATURES if feat not in dropped]
    if not active:
        raise ValueError("--drop-features cannot drop every model feature")
    return active


def monotone_constraints_for(feature_names: Sequence[str]) -> tuple[int, ...]:
    """Build XGBoost monotone_constraints tuple matching feature_names order."""
    return tuple(1 if feat in INCREASING else 0 for feat in feature_names)


def count_valid_cutoffs(
    df: pd.DataFrame,
    cutoffs: Sequence[str] | None = None,
    label_col: str = "label",
) -> int:
    """Count cutoffs whose rows contain both classes (valid for two-class metrics)."""
    if df.empty:
        return 0
    scope = df if cutoffs is None else df[df["cutoff"].astype(str).isin(set(cutoffs))]
    if scope.empty:
        return 0
    valid = 0
    for _, grp in scope.groupby(scope["cutoff"].astype(str)):
        if grp[label_col].nunique() >= 2:
            valid += 1
    return valid


def resolve_auto_holdout(
    positives_per_cutoff: Sequence[int],
    min_test_cutoffs: int = MIN_TEST_CUTOFFS,
    min_test_positives: int = MIN_TEST_POSITIVES,
    max_test_fraction: float = MAX_TEST_FRACTION,
) -> tuple[int, str]:
    """Choose smallest k >= min_test_cutoffs reaching min_test_positives within cap."""
    total_cutoffs = len(positives_per_cutoff)
    if total_cutoffs < 2:
        raise ValueError("Need at least 2 unique cutoffs for a chronological split")

    max_cutoffs = max(1, min(total_cutoffs - 1, math.floor(total_cutoffs * max_test_fraction)))
    if max_cutoffs < min_test_cutoffs:
        return max_cutoffs, "insufficient"

    for k in range(min_test_cutoffs, max_cutoffs + 1):
        pos = int(sum(positives_per_cutoff[-k:]))
        if pos >= min_test_positives:
            return k, "ok"

    return max_cutoffs, "insufficient"


def resolve_holdout_plan(
    df: pd.DataFrame,
    unique_cutoffs: list[str],
    n_test_cutoffs: int | str,
    min_test_positives: int = MIN_TEST_POSITIVES,
    min_test_cutoffs: int = MIN_TEST_CUTOFFS,
    max_test_fraction: float = MAX_TEST_FRACTION,
    label_col: str = "label",
) -> dict[str, Any]:
    """Resolve holdout cutoff count, valid two-class cutoffs, positives, and status."""
    total_cutoffs = len(unique_cutoffs)
    if total_cutoffs < 2:
        raise ValueError("Need at least 2 unique cutoffs for a chronological split")

    positives_per_cutoff = [
        int(df.loc[df["cutoff"].astype(str) == c, label_col].sum()) for c in unique_cutoffs
    ]
    max_cutoffs = max(1, min(total_cutoffs - 1, math.floor(total_cutoffs * max_test_fraction)))

    if isinstance(n_test_cutoffs, str) and n_test_cutoffs.lower() == "auto":
        n_test, status = resolve_auto_holdout(
            positives_per_cutoff,
            min_test_cutoffs=min_test_cutoffs,
            min_test_positives=min_test_positives,
            max_test_fraction=max_test_fraction,
        )
    else:
        n_test = int(n_test_cutoffs)
        if n_test < 1 or n_test >= total_cutoffs:
            raise ValueError(
                f"n_test_cutoffs must be between 1 and {total_cutoffs - 1}, got {n_test}"
            )
        pos_sel = int(sum(positives_per_cutoff[-n_test:]))
        status = (
            "ok"
            if (n_test >= min_test_cutoffs and pos_sel >= min_test_positives)
            else "insufficient"
        )

    test_cutoffs = unique_cutoffs[-n_test:]
    test_positives = int(sum(positives_per_cutoff[-n_test:]))
    valid_cutoffs = count_valid_cutoffs(df, test_cutoffs, label_col=label_col)
    return {
        "total_cutoffs": total_cutoffs,
        "max_cutoffs": max_cutoffs,
        "test_cutoffs": n_test,
        "valid_cutoffs": valid_cutoffs,
        "test_positives": test_positives,
        "status": status,
        "test_cutoffs_list": test_cutoffs,
    }


def _parse_test_cutoff_count(
    df: pd.DataFrame,
    unique_cutoffs: list[str],
    n_test_cutoffs: int | str,
    min_test_positives: int,
    min_test_cutoffs: int = MIN_TEST_CUTOFFS,
    max_test_fraction: float = MAX_TEST_FRACTION,
) -> int:
    """Resolve integer or 'auto' test cutoff count without exceeding MAX_TEST_FRACTION."""
    return int(
        resolve_holdout_plan(
            df=df,
            unique_cutoffs=unique_cutoffs,
            n_test_cutoffs=n_test_cutoffs,
            min_test_positives=min_test_positives,
            min_test_cutoffs=min_test_cutoffs,
            max_test_fraction=max_test_fraction,
        )["test_cutoffs"]
    )


def chronological_split(
    df: pd.DataFrame,
    n_test_cutoffs: int | str,
    window_days: int = 90,
    min_test_positives: int = MIN_TEST_POSITIVES,
    min_test_cutoffs: int = MIN_TEST_CUTOFFS,
    label_col: str = "label",
    test_label_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically by cutoff date and purge overlapping train windows."""
    if df.empty:
        raise ValueError("Dataset is empty")
    eff_test_col = test_label_col or label_col
    for col in (label_col, eff_test_col):
        if col not in df.columns:
            raise KeyError(f"Label column {col!r} not found in dataset columns")

    # Sort cutoffs chronologically by parsed timestamp rather than row order.
    unique_cutoffs = sorted(
        df["cutoff"].astype(str).unique(),
        key=lambda c: pd.Timestamp(c),
    )
    plan = resolve_holdout_plan(
        df=df,
        unique_cutoffs=unique_cutoffs,
        n_test_cutoffs=n_test_cutoffs,
        min_test_positives=min_test_positives,
        min_test_cutoffs=min_test_cutoffs,
        label_col=eff_test_col,
    )
    n_test = int(plan["test_cutoffs"])

    test_cutoffs = unique_cutoffs[-n_test:]
    min_test_dt = pd.Timestamp(test_cutoffs[0])
    # Purge any train cutoff T whose half-open label window [T, T + window_days)
    # overlaps the test period (>= min_test_dt). When step == window_days,
    # T + window_days == min_test_dt so nothing is purged.
    purge_limit = min_test_dt - pd.Timedelta(days=window_days)

    candidate_train_cutoffs = unique_cutoffs[:-n_test]
    kept_train_cutoffs = [
        c for c in candidate_train_cutoffs if pd.Timestamp(c) <= purge_limit
    ]
    n_purged = len(candidate_train_cutoffs) - len(kept_train_cutoffs)

    train_df = df[df["cutoff"].astype(str).isin(kept_train_cutoffs)].copy()
    test_df = df[df["cutoff"].astype(str).isin(test_cutoffs)].copy()
    if label_col != "label":
        train_df["label"] = train_df[label_col].astype(int)
    if eff_test_col != "label":
        test_df["label"] = test_df[eff_test_col].astype(int)

    if train_df.empty:
        raise ValueError(
            "No training rows remain after purging overlapping label windows "
            f"(purged {n_purged} cutoffs)."
        )

    max_train_dt = pd.Timestamp(train_df["cutoff"].max())
    assert max_train_dt <= purge_limit, (
        f"Temporal leakage detected: max train cutoff {max_train_dt.date()} > "
        f"purge limit {purge_limit.date()}"
    )

    test_positives = int(test_df["label"].sum())
    logger.info(
        "Chronological split: %d train rows (%d cutoffs, %d purged) | "
        "%d test rows (%d cutoffs, %d positives)",
        len(train_df),
        len(kept_train_cutoffs),
        n_purged,
        len(test_df),
        len(test_cutoffs),
        test_positives,
    )
    if test_positives < 30:
        logger.warning(
            "LOW TEST POSITIVES (%d < 30): precision@10%% on a small positive count is noisy!",
            test_positives,
        )

    return train_df, test_df


def build_xgb_classifier(
    train_df: pd.DataFrame,
    variant: str = "xgboost",
    feature_names: Sequence[str] | None = None,
) -> XGBClassifier:
    """Create an unfitted XGBClassifier for xgboost, xgboost_mono, or xgboost_small."""
    y_train = train_df["label"].to_numpy(dtype=int)
    pos = int(y_train.sum())
    neg = len(y_train) - pos
    scale_pos_weight = neg / max(pos, 1)
    active_features = list(feature_names) if feature_names is not None else FEATURES

    if variant == "xgboost":
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            eval_metric="aucpr",
            random_state=42,
            scale_pos_weight=scale_pos_weight,
        )
    if variant == "xgboost_mono":
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            eval_metric="aucpr",
            random_state=42,
            scale_pos_weight=scale_pos_weight,
            monotone_constraints=monotone_constraints_for(active_features),
        )
    if variant == "xgboost_small":
        return XGBClassifier(
            max_depth=2,
            n_estimators=150,
            learning_rate=0.05,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            random_state=0,
        )
    raise ValueError(f"Unknown XGBoost variant: {variant!r}")


def fit_xgb(
    train_df: pd.DataFrame,
    variant: str = "xgboost",
    feature_names: Sequence[str] | None = None,
) -> XGBClassifier:
    """Fit the requested XGBoost variant on train_df[feature_names]."""
    active_features = list(feature_names) if feature_names is not None else FEATURES
    assert not (set(active_features) & set(EXCLUDED))
    model = build_xgb_classifier(train_df, variant=variant, feature_names=active_features)
    model.fit(train_df[active_features], train_df["label"].to_numpy(dtype=int))
    return model


def _fit_logistic_regression(
    train_df: pd.DataFrame,
    feature_names: Sequence[str] | None = None,
) -> Pipeline:
    """Fit a balanced logistic regression baseline with median+indicator imputation and scaling."""
    active_features = list(feature_names) if feature_names is not None else FEATURES
    pipe = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
    )
    pipe.fit(train_df[active_features], train_df["label"].to_numpy(dtype=int))
    return pipe


def select_sliding_train_cutoffs(
    candidate_cutoffs: list[str],
    test_cutoff: str,
    window_days: int = 90,
    max_train_cutoffs: int = SLIDING_MAX_CUTOFFS,
) -> list[str]:
    """Return up to the latest max_train_cutoffs purged cutoffs before test_cutoff."""
    ordered = sorted(candidate_cutoffs, key=lambda c: pd.Timestamp(c))
    purge_limit = pd.Timestamp(test_cutoff) - pd.Timedelta(days=window_days)
    purged = [c for c in ordered if pd.Timestamp(c) <= purge_limit]
    return purged[-max_train_cutoffs:]


def score_all_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
    sliding_train_df: pd.DataFrame | None = None,
    feature_names: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Generate test prediction scores for baselines, XGBoost variants, and ablations."""
    active_features = list(feature_names) if feature_names is not None else FEATURES
    rng = np.random.default_rng(seed)
    scores: dict[str, np.ndarray] = {
        "random": rng.random(len(test_df)),
        "churn_only": np.nan_to_num(test_df["churn"].to_numpy(dtype=float), nan=0.0),
        "max_ccn_only": np.nan_to_num(test_df["max_ccn"].to_numpy(dtype=float), nan=0.0),
        "nloc_only": np.nan_to_num(test_df["nloc"].to_numpy(dtype=float), nan=0.0),
        "prior_bugfixes": np.nan_to_num(
            test_df["prior_bugfixes"].to_numpy(dtype=float), nan=0.0
        ),
    }

    lr_model = _fit_logistic_regression(train_df, feature_names=active_features)
    scores["logistic_regression"] = lr_model.predict_proba(test_df[active_features])[:, 1]

    xgb_model = fit_xgb(train_df, variant="xgboost", feature_names=active_features)
    scores["xgboost"] = xgb_model.predict_proba(test_df[active_features])[:, 1]

    xgb_small_model = fit_xgb(train_df, variant="xgboost_small", feature_names=active_features)
    scores["xgboost_small"] = xgb_small_model.predict_proba(test_df[active_features])[:, 1]

    no_age_features = [f for f in active_features if f != "file_age_days"] or active_features
    xgb_small_no_age_model = fit_xgb(
        train_df,
        variant="xgboost_small",
        feature_names=no_age_features,
    )
    scores["xgboost_small_no_age"] = xgb_small_no_age_model.predict_proba(
        test_df[no_age_features]
    )[:, 1]

    if sliding_train_df is not None and sliding_train_df["label"].nunique() >= 2:
        xgb_sliding_model = fit_xgb(sliding_train_df, variant="xgboost", feature_names=active_features)
        scores["xgboost_sliding"] = xgb_sliding_model.predict_proba(test_df[active_features])[:, 1]
    else:
        scores["xgboost_sliding"] = scores["xgboost"].copy()

    xgb_mono_model = fit_xgb(train_df, variant="xgboost_mono", feature_names=active_features)
    scores["xgboost_mono"] = xgb_mono_model.predict_proba(test_df[active_features])[:, 1]

    xgb_mono_no_age_model = fit_xgb(
        train_df,
        variant="xgboost_mono",
        feature_names=no_age_features,
    )
    scores["xgboost_mono_no_age"] = xgb_mono_no_age_model.predict_proba(
        test_df[no_age_features]
    )[:, 1]

    return scores


def _per_cutoff_ranking_means(
    scored_df: pd.DataFrame,
    score_col: str,
) -> dict[str, float]:
    """Average per-cutoff P@3, P@5, and recall@20%LOC over cutoffs with >=1 positive."""
    per_cutoff: list[dict[str, float]] = []
    for _, group in scored_df.groupby("cutoff"):
        if group["label"].sum() >= 1:
            per_cutoff.append(evaluate_cutoff_ranking(group, score_col))

    if not per_cutoff:
        return {
            "precision_at_3": float("nan"),
            "precision_at_5": float("nan"),
            "recall_at_20_loc": float("nan"),
        }

    frame = pd.DataFrame(per_cutoff)
    return {
        "precision_at_3": float(frame["precision_at_3"].mean()),
        "precision_at_5": float(frame["precision_at_5"].mean()),
        "recall_at_20_loc": float(frame["recall_at_20_loc"].mean()),
    }


def evaluate_holdout(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    window_days: int = 90,
    feature_names: Sequence[str] | None = None,
    holdout_status: str | None = None,
) -> pd.DataFrame:
    """Evaluate all models on a single chronological holdout split."""
    train_cutoffs = sorted(train_df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    test_cutoffs = sorted(test_df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    first_test_cutoff = test_cutoffs[0]
    sliding_cutoffs = select_sliding_train_cutoffs(
        train_cutoffs,
        first_test_cutoff,
        window_days=window_days,
    )
    sliding_train_df = train_df[train_df["cutoff"].astype(str).isin(sliding_cutoffs)]

    y_test = test_df["label"].to_numpy(dtype=int)
    n_test_cutoffs = len(test_cutoffs)
    valid_cutoffs = count_valid_cutoffs(test_df, test_cutoffs)
    test_positives = int(y_test.sum())
    status = (
        holdout_status
        if holdout_status is not None
        else (
            "ok"
            if (n_test_cutoffs >= MIN_TEST_CUTOFFS and test_positives >= MIN_TEST_POSITIVES)
            else "insufficient"
        )
    )

    model_scores = score_all_models(
        train_df,
        test_df,
        sliding_train_df=sliding_train_df,
        feature_names=feature_names,
    )

    rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        scores = model_scores[model_name]
        metrics = evaluate_scores(y_test, scores, warn_single_class=False)
        scored_view = test_df[["cutoff", "nloc", "label"]].copy()
        scored_view["_score"] = scores
        extra = _per_cutoff_ranking_means(scored_view, "_score")
        rows.append(
            {
                "model": model_name,
                **metrics,
                **extra,
                "test_cutoffs": n_test_cutoffs,
                "valid_cutoffs": valid_cutoffs,
                "test_positives": test_positives,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def run_walk_forward(
    df: pd.DataFrame,
    min_train_cutoffs: int = 8,
    window_days: int = 90,
    feature_names: Sequence[str] | None = None,
    label_col: str = "label",
    test_label_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run expanding and 24-cutoff sliding walk-forward evaluation with purging."""
    eff_test_col = test_label_col or label_col
    for col in (label_col, eff_test_col):
        if col not in df.columns:
            raise KeyError(f"Label column {col!r} not found in dataset columns")

    unique_cutoffs = sorted(
        df["cutoff"].astype(str).unique(),
        key=lambda c: pd.Timestamp(c),
    )
    if len(unique_cutoffs) <= min_train_cutoffs:
        raise ValueError(
            f"Need > {min_train_cutoffs} cutoffs for walk-forward evaluation, got {len(unique_cutoffs)}"
        )

    fold_rows: list[dict[str, Any]] = []
    pooled_frames: list[pd.DataFrame] = []
    zero_pos_folds = 0

    for idx in range(min_train_cutoffs, len(unique_cutoffs)):
        test_cutoff = unique_cutoffs[idx]
        test_dt = pd.Timestamp(test_cutoff)
        purge_limit = test_dt - pd.Timedelta(days=window_days)

        train_cutoffs = [
            c for c in unique_cutoffs[:idx] if pd.Timestamp(c) <= purge_limit
        ]
        if not train_cutoffs:
            continue

        train_df = df[df["cutoff"].astype(str).isin(train_cutoffs)].copy()
        if label_col != "label":
            train_df["label"] = train_df[label_col].astype(int)
        if train_df["label"].nunique() < 2:
            continue

        sliding_cutoffs = select_sliding_train_cutoffs(
            unique_cutoffs[:idx],
            test_cutoff,
            window_days=window_days,
        )
        sliding_train_df = df[df["cutoff"].astype(str).isin(sliding_cutoffs)].copy()
        if label_col != "label":
            sliding_train_df["label"] = sliding_train_df[label_col].astype(int)

        test_df = df[df["cutoff"].astype(str) == test_cutoff].copy()
        if eff_test_col != "label":
            test_df["label"] = test_df[eff_test_col].astype(int)
        y_test = test_df["label"].to_numpy(dtype=int)
        n_pos = int(y_test.sum())
        if n_pos == 0:
            zero_pos_folds += 1

        model_scores = score_all_models(
            train_df,
            test_df,
            seed=42 + idx,
            sliding_train_df=sliding_train_df,
            feature_names=feature_names,
        )
        for model_name in MODEL_ORDER:
            scores = model_scores[model_name]
            metrics = evaluate_scores(y_test, scores, warn_single_class=False)
            fold_view = test_df[["nloc", "label"]].copy()
            fold_view["_score"] = scores
            cutoff_rank = evaluate_cutoff_ranking(fold_view, "_score")
            fold_rows.append(
                {
                    "cutoff": test_cutoff,
                    "model": model_name,
                    "n_rows": len(test_df),
                    "n_positives": n_pos,
                    **metrics,
                    "precision_at_3": cutoff_rank["precision_at_3"],
                    "precision_at_5": cutoff_rank["precision_at_5"],
                    "recall_at_20_loc": cutoff_rank["recall_at_20_loc"],
                }
            )
            pooled_frames.append(
                pd.DataFrame(
                    {
                        "cutoff": test_cutoff,
                        "model": model_name,
                        "y_true": y_test,
                        "nloc": test_df["nloc"].to_numpy(dtype=float),
                        "score": scores,
                    }
                )
            )

    if zero_pos_folds > 0:
        logger.info(
            "Walk-forward: %d fold(s) had 0 positives (per-fold ranking metrics NaN; included in pooled AUCs).",
            zero_pos_folds,
        )

    folds_df = pd.DataFrame(fold_rows)
    pooled_df = pd.concat(pooled_frames, ignore_index=True) if pooled_frames else pd.DataFrame()
    return folds_df, pooled_df


def walk_forward(
    df: pd.DataFrame,
    min_train_cutoffs: int = 8,
    window_days: int = 90,
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Run walk-forward evaluation and return one metric row per (cutoff, model)."""
    folds_df, _ = run_walk_forward(
        df,
        min_train_cutoffs=min_train_cutoffs,
        window_days=window_days,
        feature_names=feature_names,
    )
    return folds_df


RANK_METRIC_KEYS: tuple[str, ...] = (
    "precision_at_3",
    "precision_at_5",
    "precision_at_10",
    "recall_at_10",
    "lift_at_10",
    "recall_at_20_loc",
)


def _bootstrap_ci(
    values_by_cutoff: dict[str, tuple[np.ndarray, np.ndarray]],
    pos_cutoffs: list[str],
    all_cutoffs: list[str],
    per_cutoff_ranking: dict[str, dict[str, float]],
    n_bootstraps: int,
    rng: np.random.Generator,
) -> dict[str, tuple[float, float]]:
    """Compute seeded 95% cutoff-cluster bootstrap CIs for pooled AUCs and per-cutoff ranking."""
    auc_samples: dict[str, list[float]] = {"roc_auc": [], "pr_auc": []}
    rank_samples: dict[str, list[float]] = {key: [] for key in RANK_METRIC_KEYS}

    for _ in range(n_bootstraps):
        drawn_all = rng.choice(all_cutoffs, size=len(all_cutoffs), replace=True)
        y_boot = np.concatenate([values_by_cutoff[c][0] for c in drawn_all])
        s_boot = np.concatenate([values_by_cutoff[c][1] for c in drawn_all])
        if len(np.unique(y_boot)) >= 2:
            boot_metrics = evaluate_scores(y_boot, s_boot, warn_single_class=False)
            auc_samples["roc_auc"].append(boot_metrics["roc_auc"])
            auc_samples["pr_auc"].append(boot_metrics["pr_auc"])

        if pos_cutoffs:
            drawn_pos = rng.choice(pos_cutoffs, size=len(pos_cutoffs), replace=True)
            for metric_name in RANK_METRIC_KEYS:
                vals = [per_cutoff_ranking[c][metric_name] for c in drawn_pos]
                rank_samples[metric_name].append(float(np.nanmean(vals)))

    cis: dict[str, tuple[float, float]] = {}
    for metric_name, samples in {**auc_samples, **rank_samples}.items():
        finite = [v for v in samples if np.isfinite(v)]
        if finite:
            lo, hi = np.percentile(finite, [2.5, 97.5])
            cis[metric_name] = (float(lo), float(hi))
        else:
            cis[metric_name] = (float("nan"), float("nan"))
    return cis


def summarize_walk_forward(
    folds_df: pd.DataFrame,
    pooled_df: pd.DataFrame,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aggregate pooled AUCs, positive-cutoff ranking means/stds, and 95% bootstrap CIs."""
    if folds_df.empty or pooled_df.empty:
        raise ValueError("Walk-forward evaluation produced no valid folds")

    all_cutoffs = sorted(pooled_df["cutoff"].unique())
    pos_cutoffs = sorted(folds_df.loc[folds_df["n_positives"] >= 1, "cutoff"].unique())
    valid_cutoffs = int(
        folds_df.loc[folds_df["model"] == MODEL_ORDER[0], "roc_auc"].notna().sum()
    )

    first_model_folds = folds_df[folds_df["model"] == MODEL_ORDER[0]]
    n_pos_total = int(first_model_folds["n_positives"].sum())
    wf_status = (
        "ok"
        if (len(all_cutoffs) >= MIN_TEST_CUTOFFS and n_pos_total >= MIN_TEST_POSITIVES)
        else "insufficient"
    )
    support = {
        "n_cutoffs": len(all_cutoffs),
        "test_cutoffs": len(all_cutoffs),
        "valid_cutoffs": valid_cutoffs,
        "n_positive_cutoffs": len(pos_cutoffs),
        "n_rows": int(first_model_folds["n_rows"].sum()),
        "n_positives": n_pos_total,
        "test_positives": n_pos_total,
        "status": wf_status,
    }

    rows: list[dict[str, Any]] = []
    for idx, model_name in enumerate(MODEL_ORDER):
        m_pooled = pooled_df[pooled_df["model"] == model_name]
        pooled_metrics = evaluate_scores(
            m_pooled["y_true"].to_numpy(),
            m_pooled["score"].to_numpy(),
            warn_single_class=False,
        )

        per_cutoff_ranking: dict[str, dict[str, float]] = {}
        values_by_cutoff: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for c, group in m_pooled.groupby("cutoff"):
            y_c = group["y_true"].to_numpy(dtype=int)
            s_c = group["score"].to_numpy(dtype=float)
            values_by_cutoff[c] = (y_c, s_c)
            if y_c.sum() >= 1:
                cutoff_df = group.rename(columns={"y_true": "label"})
                per_cutoff_ranking[c] = evaluate_cutoff_ranking(cutoff_df, "score")

        rng = np.random.default_rng(seed + idx)
        cis = _bootstrap_ci(
            values_by_cutoff=values_by_cutoff,
            pos_cutoffs=pos_cutoffs,
            all_cutoffs=all_cutoffs,
            per_cutoff_ranking=per_cutoff_ranking,
            n_bootstraps=n_bootstraps,
            rng=rng,
        )

        m_folds = folds_df[folds_df["model"] == model_name]
        pos_folds = m_folds[m_folds["n_positives"] >= 1]
        roc_std = (
            float(m_folds["roc_auc"].dropna().std(ddof=1))
            if m_folds["roc_auc"].notna().sum() > 1
            else float("nan")
        )
        pr_std = (
            float(m_folds["pr_auc"].dropna().std(ddof=1))
            if m_folds["pr_auc"].notna().sum() > 1
            else float("nan")
        )

        row_data: dict[str, Any] = {
            "model": model_name,
            "roc_auc": pooled_metrics["roc_auc"],
            "roc_auc_std": roc_std,
            "roc_auc_ci_low": cis["roc_auc"][0],
            "roc_auc_ci_high": cis["roc_auc"][1],
            "pr_auc": pooled_metrics["pr_auc"],
            "pr_auc_std": pr_std,
            "pr_auc_ci_low": cis["pr_auc"][0],
            "pr_auc_ci_high": cis["pr_auc"][1],
        }
        for key in RANK_METRIC_KEYS:
            vals = [per_cutoff_ranking[c][key] for c in pos_cutoffs]
            row_data[key] = float(np.mean(vals)) if vals else float("nan")
            row_data[f"{key}_std"] = (
                float(pos_folds[key].std(ddof=1)) if len(pos_folds) > 1 else float("nan")
            )
            row_data[f"{key}_ci_low"] = cis[key][0]
            row_data[f"{key}_ci_high"] = cis[key][1]
        rows.append(row_data)

    return pd.DataFrame(rows), support


def shuffled_label_check(
    train: pd.DataFrame,
    test: pd.DataFrame,
    build_model: Callable[[], Any],
    features: list[str],
    n_seeds: int = 30,
) -> dict[str, Any]:
    """Run a label-permutation null check by shuffling only y_train over n_seeds."""
    y_train = train["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)

    real_model = build_model().fit(train[features], y_train)
    real_probs = real_model.predict_proba(test[features])[:, 1]
    real_auc = float(roc_auc_score(y_test, real_probs))

    aucs: list[float] = []
    for seed in range(n_seeds):
        y_shuffled = np.random.default_rng(seed).permutation(y_train)
        model = build_model().fit(train[features], y_shuffled)
        probs = model.predict_proba(test[features])[:, 1]
        aucs.append(float(roc_auc_score(y_test, probs)))

    mean = float(np.mean(aucs))
    sd = float(np.std(aucs))
    mx = float(np.max(aucs))
    p_value = (1 + sum(a >= real_auc for a in aucs)) / (n_seeds + 1)
    status = "SIGNIFICANT" if p_value < 0.05 else "NOT SIGNIFICANT"
    return {
        "mean": mean,
        "sd": sd,
        "max": mx,
        "real_auc": real_auc,
        "p_value": float(p_value),
        "status": status,
    }


def split_integrity_check(
    train: pd.DataFrame,
    test: pd.DataFrame,
    build_model: Callable[[], Any],
    features: list[str],
    n_seeds: int = 30,
) -> dict[str, Any]:
    """Shuffle all labels across train and test together to verify split separation."""
    all_labels = np.concatenate(
        [
            train["label"].to_numpy(dtype=int),
            test["label"].to_numpy(dtype=int),
        ]
    )
    n_train = len(train)

    aucs: list[float] = []
    for seed in range(n_seeds):
        permuted = np.random.default_rng(seed).permutation(all_labels)
        y_train_perm = permuted[:n_train]
        y_test_perm = permuted[n_train:]
        if len(np.unique(y_train_perm)) < 2 or len(np.unique(y_test_perm)) < 2:
            continue
        model = build_model().fit(train[features], y_train_perm)
        probs = model.predict_proba(test[features])[:, 1]
        aucs.append(float(roc_auc_score(y_test_perm, probs)))

    if not aucs:
        return {"mean": float("nan"), "sd": float("nan"), "max": float("nan"), "status": "SKIPPED"}

    mean = float(np.mean(aucs))
    sd = float(np.std(aucs))
    mx = float(np.max(aucs))
    status = "FAIL" if mean > 0.60 else "PASS"
    return {"mean": mean, "sd": sd, "max": mx, "status": status}


def _clean_json_value(value: Any) -> Any:
    """Convert numpy scalars and NaNs into strict JSON-serializable Python values."""
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {k: _clean_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_json_value(v) for v in value]
    return value


def select_default_model_variant(wf_summary: pd.DataFrame) -> tuple[str, str]:
    """Select xgboost_mono by default unless its walk-forward ROC-AUC drops > 0.01 vs xgboost."""
    by_model = wf_summary.set_index("model")
    auc_mono = float(by_model.loc["xgboost_mono", "roc_auc"])
    auc_xgb = float(by_model.loc["xgboost", "roc_auc"])
    if np.isfinite(auc_mono) and np.isfinite(auc_xgb) and (auc_xgb - auc_mono) > 0.01:
        diff = auc_xgb - auc_mono
        return (
            "xgboost",
            f"Saved model selection: xgboost (xgboost_mono walk-forward ROC-AUC {auc_mono:.3f} "
            f"is lower than xgboost {auc_xgb:.3f} by {diff:.3f} > 0.010).",
        )
    return (
        "xgboost_mono",
        f"Saved model selection: xgboost_mono (walk-forward ROC-AUC {auc_mono:.3f} "
        f"vs xgboost {auc_xgb:.3f}, within 0.010 tolerance).",
    )


def save_model_artifacts(
    model: XGBClassifier,
    df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    wf_summary: pd.DataFrame,
    wf_support: dict[str, int],
    model_dir: Path,
    name: str,
    model_variant: str = "xgboost",
    feature_names: Sequence[str] | None = None,
) -> tuple[Path, Path]:
    """Save the full-data XGBoost model and metadata JSON under model_dir."""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{name}.json"
    meta_path = model_dir / f"{name}_meta.json"
    active_features = list(feature_names) if feature_names is not None else FEATURES

    model.save_model(str(model_path))

    cutoffs = sorted(df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    n_pos = int(df["label"].sum())
    meta = {
        "name": name,
        "model_variant": model_variant,
        "features": active_features,
        "cutoff_range": {
            "first_cutoff": cutoffs[0],
            "last_cutoff": cutoffs[-1],
            "n_cutoffs": len(cutoffs),
        },
        "n_rows": len(df),
        "n_positives": n_pos,
        "positive_rate": n_pos / len(df) if len(df) else 0.0,
        "label_config_hash": label_config_hash(),
        "holdout_metrics": holdout_df.to_dict(orient="records"),
        "walk_forward_support": wf_support,
        "walk_forward_metrics": wf_summary.to_dict(orient="records"),
    }
    meta_path.write_text(
        json.dumps(_clean_json_value(meta), indent=2),
        encoding="utf-8",
    )
    return model_path, meta_path


def _format_holdout_table(holdout_df: pd.DataFrame) -> str:
    """Format the single holdout evaluation table."""
    cols = [
        "model",
        "roc_auc",
        "pr_auc",
        "precision_at_3",
        "precision_at_5",
        "precision_at_10",
        "recall_at_10",
        "lift_at_10",
        "recall_at_20_loc",
    ]
    for extra_col in ("test_cutoffs", "valid_cutoffs", "test_positives", "status"):
        if extra_col in holdout_df.columns:
            cols.append(extra_col)
    display = holdout_df[cols].rename(
        columns={
            "precision_at_3": "P@3",
            "precision_at_5": "P@5",
            "precision_at_10": "P@10%",
            "recall_at_10": "R@10%",
            "lift_at_10": "lift@10%",
            "recall_at_20_loc": "recall@20%LOC",
        }
    )
    return display.to_string(index=False, float_format=lambda x: f"{x:.3f}")


def _fmt_metric_ci(mean: float, std: float, lo: float, hi: float) -> str:
    """Format a metric as 'mean±std [lo, hi]'."""
    if not np.isfinite(mean):
        return "nan"
    std_str = f"{std:.3f}" if np.isfinite(std) else "nan"
    ci_str = f"[{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) and np.isfinite(hi) else "[nan, nan]"
    return f"{mean:.3f}±{std_str} {ci_str}"


def _format_walk_forward_table(wf_summary: pd.DataFrame) -> str:
    """Format the walk-forward table with std devs and 95% bootstrap CIs."""
    rows: list[dict[str, str]] = []
    for _, row in wf_summary.iterrows():
        rows.append(
            {
                "model": str(row["model"]),
                "roc_auc": _fmt_metric_ci(
                    row["roc_auc"],
                    row["roc_auc_std"],
                    row["roc_auc_ci_low"],
                    row["roc_auc_ci_high"],
                ),
                "pr_auc": _fmt_metric_ci(
                    row["pr_auc"],
                    row["pr_auc_std"],
                    row["pr_auc_ci_low"],
                    row["pr_auc_ci_high"],
                ),
                "P@3": _fmt_metric_ci(
                    row["precision_at_3"],
                    row["precision_at_3_std"],
                    row["precision_at_3_ci_low"],
                    row["precision_at_3_ci_high"],
                ),
                "P@5": _fmt_metric_ci(
                    row["precision_at_5"],
                    row["precision_at_5_std"],
                    row["precision_at_5_ci_low"],
                    row["precision_at_5_ci_high"],
                ),
                "P@10%": _fmt_metric_ci(
                    row["precision_at_10"],
                    row["precision_at_10_std"],
                    row["precision_at_10_ci_low"],
                    row["precision_at_10_ci_high"],
                ),
                "R@10%": _fmt_metric_ci(
                    row["recall_at_10"],
                    row["recall_at_10_std"],
                    row["recall_at_10_ci_low"],
                    row["recall_at_10_ci_high"],
                ),
                "lift@10%": _fmt_metric_ci(
                    row["lift_at_10"],
                    row["lift_at_10_std"],
                    row["lift_at_10_ci_low"],
                    row["lift_at_10_ci_high"],
                ),
                "recall@20%LOC": _fmt_metric_ci(
                    row["recall_at_20_loc"],
                    row["recall_at_20_loc_std"],
                    row["recall_at_20_loc_ci_low"],
                    row["recall_at_20_loc_ci_high"],
                ),
            }
        )
    return pd.DataFrame(rows).to_string(index=False)


def _get_git_commit_hash(cwd: Path | None = None) -> str:
    """Return the current repository HEAD commit hash via git rev-parse HEAD."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )
    except OSError as exc:
        logger.warning("Could not run git rev-parse HEAD: %s", exc)
        return "unknown"

    if result.returncode != 0:
        logger.warning("git rev-parse HEAD failed: %s", result.stderr.strip())
        return "unknown"
    return result.stdout.strip()


def compute_paired_comparisons(
    folds_df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]] = PAIRED_COMPARISONS,
    metric: str = "roc_auc",
    n_boot: int = 2000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Compute paired per-cutoff bootstrap diffs for each requested (model_a, model_b) pair."""
    results: list[dict[str, Any]] = []
    for model_a, model_b in pairs:
        sub_a = folds_df[folds_df["model"] == model_a]
        sub_b = folds_df[folds_df["model"] == model_b]
        map_a = dict(zip(sub_a["cutoff"].astype(str), sub_a[metric].astype(float)))
        map_b = dict(zip(sub_b["cutoff"].astype(str), sub_b[metric].astype(float)))
        diff = paired_bootstrap_diff(map_a, map_b, n_boot=n_boot, seed=seed)
        results.append(
            {
                "name": f"{model_a} vs {model_b}",
                "model_a": model_a,
                "model_b": model_b,
                **diff,
                "direction": direction_label(diff.get("ci_low"), diff.get("ci_high")),
            }
        )
    return results


def _format_paired_comparison_lines(
    comparisons: Sequence[dict[str, Any]],
    min_valid_cutoffs: int = MIN_TEST_CUTOFFS,
) -> list[str]:
    """Render paired bootstrap ROC-AUC comparison lines for stdout and markdown."""
    lines: list[str] = []
    for item in comparisons:
        a, b = item["model_a"], item["model_b"]
        n_cut = int(item["n_cutoffs"])
        mean_diff = item["mean_diff"]
        lo = item["ci_low"]
        hi = item["ci_high"]
        if n_cut < min_valid_cutoffs or not np.isfinite(mean_diff):
            lines.append(f"{a} vs {b}: insufficient (n={n_cut})")
            continue
        direction = item.get("direction") or direction_label(lo, hi)
        sig = "YES" if item["excludes_zero"] else "NO"
        lines.append(
            f"{a} vs {b}: mean diff {mean_diff:+.3f}, "
            f"95% CI [{lo:+.3f}, {hi:+.3f}], direction: {direction}, "
            f"excludes 0: {sig} (n={n_cut} cutoffs)"
        )
    return lines


def write_results_report(
    report_path: Path,
    name: str,
    dataset_csv: Path,
    df: pd.DataFrame,
    test_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    wf_summary: pd.DataFrame,
    wf_support: dict[str, Any],
    sanity_lines: list[str] | None,
    paired_lines: list[str] | None = None,
    paired_comparisons: Sequence[dict[str, Any]] | None = None,
    sanity_data: dict[str, Any] | None = None,
) -> Path:
    """Write evaluation tables, metadata, label config hash, git commit, and docs/results/<name>.json."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cutoffs = sorted(df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    total_pos = int(df["label"].sum())
    pos_rate = (total_pos / len(df) * 100.0) if len(df) else 0.0
    git_hash = _get_git_commit_hash(Path.cwd())
    lbl_hash = label_config_hash()

    h_test_cutoffs = int(holdout_df["test_cutoffs"].iloc[0]) if "test_cutoffs" in holdout_df.columns else int(test_df["cutoff"].nunique())
    h_valid_cutoffs = int(holdout_df["valid_cutoffs"].iloc[0]) if "valid_cutoffs" in holdout_df.columns else count_valid_cutoffs(test_df)
    h_test_pos = int(holdout_df["test_positives"].iloc[0]) if "test_positives" in holdout_df.columns else int(test_df["label"].sum())
    h_status = str(holdout_df["status"].iloc[0]) if "status" in holdout_df.columns else ("ok" if (h_test_cutoffs >= MIN_TEST_CUTOFFS and h_test_pos >= MIN_TEST_POSITIVES) else "insufficient")

    wf_valid = int(wf_support.get("valid_cutoffs", wf_support["n_positive_cutoffs"]))
    wf_status = str(wf_support.get("status", "ok"))

    lines = [
        f"# CodeRisk AI Evaluation Report: `{name}`",
        "",
        f"- **Dataset:** `{dataset_csv}`",
        f"- **Rows:** {len(df)} | **Cutoffs:** {len(cutoffs)} ({cutoffs[0]} to {cutoffs[-1]}) | **Positives:** {total_pos} ({pos_rate:.2f}%)",
        f"- **Label config hash:** `{lbl_hash}`",
        f"- **Git commit:** `{git_hash}`",
        "",
        f"## Holdout (test_cutoffs={h_test_cutoffs}, valid_cutoffs={h_valid_cutoffs}, test_positives={h_test_pos}, status={h_status}; {len(test_df)} rows)",
        "",
        "```text",
        _format_holdout_table(holdout_df),
        "```",
        "",
        "## Walk-Forward Primary Evaluation "
        f"(test_cutoffs={wf_support['n_cutoffs']}, valid_cutoffs={wf_valid}, test_positives={wf_support['n_positives']}, status={wf_status}; "
        f"{wf_support['n_rows']} rows, {wf_support['n_positive_cutoffs']} positive cutoffs; mean±std [95% bootstrap CI])",
        "",
        "```text",
        _format_walk_forward_table(wf_summary),
        "```",
        "",
    ]
    if paired_lines:
        lines.append("## Paired Per-Cutoff ROC-AUC Comparisons (2000 bootstraps)")
        lines.append("")
        for line in paired_lines:
            lines.append(f"- `{line}`")
        lines.append("")

    if sanity_lines:
        lines.append("## Sanity checks")
        lines.append("")
        for line in sanity_lines:
            lines.append(f"- `{line}`")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")

    wf_by_model = {str(r["model"]): dict(r) for _, r in wf_summary.iterrows()} if not wf_summary.empty else {}
    holdout_by_model = {str(r["model"]): dict(r) for _, r in holdout_df.iterrows()} if not holdout_df.empty else {}
    comp_rows = [
        {
            "name": item.get("name") or f"{item['model_a']} vs {item['model_b']}",
            "model_a": item["model_a"],
            "model_b": item["model_b"],
            "mean_diff": item["mean_diff"],
            "ci_low": item["ci_low"],
            "ci_high": item["ci_high"],
            "excludes_zero": bool(item.get("excludes_zero", False))
            if int(item.get("n_cutoffs", 0)) >= MIN_TEST_CUTOFFS
            else False,
            "direction": (
                item.get("direction") or direction_label(item.get("ci_low"), item.get("ci_high"))
            )
            if int(item.get("n_cutoffs", 0)) >= MIN_TEST_CUTOFFS
            else "not significant",
            "n_cutoffs": int(item.get("n_cutoffs", 0)),
        }
        for item in (paired_comparisons or [])
    ]
    json_payload = build_standard_report_payload(
        report_name=name,
        git_commit=git_hash,
        repos=[
            {
                "name": name,
                "cutoffs": len(cutoffs),
                "test_cutoffs": int(wf_support["n_cutoffs"]),
                "valid_cutoffs": wf_valid,
                "positives": int(wf_support["n_positives"]),
                "status": wf_status,
                "holdout_test_cutoffs": h_test_cutoffs,
                "holdout_valid_cutoffs": h_valid_cutoffs,
                "holdout_positives": h_test_pos,
                "holdout_status": h_status,
            }
        ],
        metrics={
            "holdout": holdout_by_model,
            "walk_forward": wf_by_model,
        },
        comparisons=comp_rows,
        sanity=sanity_data or {"null_check": {}, "split_integrity": {}},
    )
    write_standard_report_json(resolve_results_json_path(report_path, name), json_payload)
    return report_path


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for model training and evaluation."""
    parser = argparse.ArgumentParser(
        description="Train and chronologically evaluate CodeRisk defect models."
    )
    parser.add_argument("dataset_csv", type=Path, help="Path to the dataset CSV.")
    parser.add_argument("--name", required=True, help="Artifact name (saved under data/models/).")
    parser.add_argument(
        "--test-cutoffs",
        default="auto",
        help="Number of latest cutoffs for holdout or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=90,
        help="Future label window in days for purging overlapping train cutoffs (default: 90).",
    )
    parser.add_argument(
        "--min-train-cutoffs",
        type=int,
        default=8,
        help="Minimum earlier cutoffs before walk-forward scoring starts (default: 8).",
    )
    parser.add_argument(
        "--min-test-positives",
        type=int,
        default=30,
        help="Target minimum positives when --test-cutoffs auto is used (default: 30).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("data/models"),
        help="Directory for saved model and metadata JSON (default: data/models).",
    )
    parser.add_argument(
        "--save-model",
        choices=("auto", "xgboost_mono", "xgboost", "xgboost_small"),
        default="auto",
        help="Which XGBoost config to save (default: auto selects xgboost_mono unless AUC drops >0.01 vs xgboost).",
    )
    parser.add_argument(
        "--drop-features",
        default="",
        help="Comma-separated list of feature names to exclude from model training.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional markdown file path to write the evaluation report.",
    )
    parser.add_argument(
        "--label-col",
        default="label",
        help="Training (and default test) label column (default: label).",
    )
    parser.add_argument(
        "--test-label-col",
        default=None,
        help="Optional separate test label column (defaults to --label-col).",
    )
    parser.add_argument(
        "--sanity",
        action="store_true",
        help="Run 30-seed label-permutation null check and split integrity check.",
    )
    parser.add_argument(
        "--keep-generated",
        action="store_true",
        help="Keep generated lookup/data files instead of dropping them.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run chronological holdout, walk-forward evaluation, and model export."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    if not args.dataset_csv.is_file():
        raise FileNotFoundError(f"Dataset CSV does not exist: {args.dataset_csv}")

    df = pd.read_csv(args.dataset_csv)
    if not args.keep_generated:
        print(format_dropped_generated_summary(df))
        df = drop_generated(df)
    active_features = resolve_active_features(args.drop_features)
    train_label_col = str(args.label_col)
    test_label_col = str(args.test_label_col or args.label_col)
    unique_cutoffs = sorted(df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    holdout_plan = resolve_holdout_plan(
        df,
        unique_cutoffs,
        n_test_cutoffs=args.test_cutoffs,
        min_test_positives=args.min_test_positives,
        label_col=test_label_col,
    )
    train_df, test_df = chronological_split(
        df,
        n_test_cutoffs=args.test_cutoffs,
        window_days=args.window,
        min_test_positives=args.min_test_positives,
        label_col=train_label_col,
        test_label_col=test_label_col,
    )
    holdout_df = evaluate_holdout(
        train_df,
        test_df,
        window_days=args.window,
        feature_names=active_features,
        holdout_status=str(holdout_plan["status"]),
    )

    folds_df, pooled_df = run_walk_forward(
        df,
        min_train_cutoffs=args.min_train_cutoffs,
        window_days=args.window,
        feature_names=active_features,
        label_col=train_label_col,
        test_label_col=test_label_col,
    )
    wf_summary, wf_support = summarize_walk_forward(folds_df, pooled_df)

    print(
        f"Holdout (test_cutoffs={holdout_plan['test_cutoffs']}, "
        f"valid_cutoffs={holdout_plan['valid_cutoffs']}, "
        f"test_positives={holdout_plan['test_positives']}, "
        f"status={holdout_plan['status']}; {len(test_df)} rows)"
    )
    print(_format_holdout_table(holdout_df))

    print(
        f"\nWalk-forward primary evaluation "
        f"(test_cutoffs={wf_support['n_cutoffs']}, valid_cutoffs={wf_support['valid_cutoffs']}, "
        f"test_positives={wf_support['n_positives']}, status={wf_support['status']}; "
        f"{wf_support['n_rows']} rows across {wf_support['n_positive_cutoffs']} positive cutoffs; "
        "mean±std [95% bootstrap CI])"
    )
    print(_format_walk_forward_table(wf_summary))

    paired_comparisons = compute_paired_comparisons(folds_df)
    paired_lines = _format_paired_comparison_lines(paired_comparisons)
    print("\nPaired per-cutoff ROC-AUC comparisons (2000 bootstraps):")
    for line in paired_lines:
        print(f"  {line}")

    if args.save_model == "auto":
        chosen_variant, selection_msg = select_default_model_variant(wf_summary)
        print(f"\n{selection_msg}")
    else:
        chosen_variant = args.save_model

    df_fit = df.copy()
    if train_label_col != "label":
        df_fit["label"] = df_fit[train_label_col].astype(int)
    final_model = fit_xgb(df_fit, variant=chosen_variant, feature_names=active_features)
    model_path, meta_path = save_model_artifacts(
        model=final_model,
        df=df_fit,
        holdout_df=holdout_df,
        wf_summary=wf_summary,
        wf_support=wf_support,
        model_dir=args.model_dir,
        name=args.name,
        model_variant=chosen_variant,
        feature_names=active_features,
    )
    print(f"\nSaved {chosen_variant} model to {model_path} and metadata to {meta_path}")

    sanity_lines: list[str] = []
    sanity_data: dict[str, Any] = {"null_check": {}, "split_integrity": {}}
    split_failed = False
    if args.sanity:
        if test_df["label"].nunique() < 2:
            null_line = "Label-permutation null check (30 shuffles): SKIPPED (test set has only one class)"
            sanity_data["null_check"] = {"status": "SKIPPED"}
        else:
            null_res = shuffled_label_check(
                train_df,
                test_df,
                lambda: build_xgb_classifier(
                    train_df,
                    variant=chosen_variant,
                    feature_names=active_features,
                ),
                active_features,
                n_seeds=30,
            )
            sanity_data["null_check"] = null_res
            null_line = (
                f"Label-permutation null check (30 shuffles): "
                f"real_auc {null_res['real_auc']:.3f} mean {null_res['mean']:.3f} "
                f"sd {null_res['sd']:.3f} max {null_res['max']:.3f} "
                f"p={null_res['p_value']:.4f} -> {null_res['status']}"
            )
        print(null_line)
        sanity_lines.append(null_line)

        split_res = split_integrity_check(
            train_df,
            test_df,
            lambda: build_xgb_classifier(
                train_df,
                variant=chosen_variant,
                feature_names=active_features,
            ),
            active_features,
            n_seeds=30,
        )
        sanity_data["split_integrity"] = split_res
        if split_res["status"] == "SKIPPED":
            split_line = "Split integrity check (30 shuffles): SKIPPED (only one class overall)"
        else:
            split_line = (
                f"Split integrity check (30 shuffles): "
                f"mean {split_res['mean']:.3f} sd {split_res['sd']:.3f} "
                f"max {split_res['max']:.3f} -> {split_res['status']}"
            )
            split_failed = split_res["status"] != "PASS"
        print(split_line)
        sanity_lines.append(split_line)

    if args.report is not None:
        report_file = write_results_report(
            report_path=args.report,
            name=args.name,
            dataset_csv=args.dataset_csv,
            df=df,
            test_df=test_df,
            holdout_df=holdout_df,
            wf_summary=wf_summary,
            wf_support=wf_support,
            sanity_lines=sanity_lines or None,
            paired_lines=paired_lines,
            paired_comparisons=paired_comparisons,
            sanity_data=sanity_data if args.sanity else None,
        )
        print(f"Wrote report to {report_file}")

    return 1 if split_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
