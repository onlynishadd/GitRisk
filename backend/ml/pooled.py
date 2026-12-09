from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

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
from backend.ml.train import (
    FEATURES,
    MAX_TEST_FRACTION,
    MIN_TEST_CUTOFFS,
    MIN_TEST_POSITIVES,
    _clean_json_value,
    _fit_logistic_regression,
    _get_git_commit_hash,
    build_xgb_classifier,
    count_valid_cutoffs,
    fit_xgb,
    resolve_holdout_plan,
    shuffled_label_check,
    split_integrity_check,
)
from backend.pipeline.dataset import label_config_hash

logger = logging.getLogger(__name__)

POOLED_MODEL_ORDER: tuple[str, ...] = (
    "random",
    "churn_only",
    "nloc_only",
    "churn_density",
    "per_repo_logistic",
    "per_repo_logistic_no_age",
    "per_repo_xgboost",
    "per_repo_xgboost_no_age",
    "per_repo_xgboost_small",
    "per_repo_xgboost_small_no_age",
    "pooled_logistic",
    "pooled_logistic_no_age",
    "pooled_xgboost",
    "pooled_xgboost_no_age",
    "pooled_xgboost_small",
    "pooled_xgboost_small_no_age",
    "pooled_own_logistic",
    "pooled_own_logistic_no_age",
    "pooled_own_xgboost",
    "pooled_own_xgboost_no_age",
    "pooled_own_xgboost_small",
    "pooled_own_xgboost_small_no_age",
)

POOLED_PAIRED_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("pooled xgboost vs nloc_only", "pooled_xgboost", "nloc_only"),
    ("pooled logistic vs nloc_only", "pooled_logistic", "nloc_only"),
    ("pooled xgboost vs per-repo xgboost", "pooled_xgboost", "per_repo_xgboost"),
    ("pooled xgboost (no age) vs pooled xgboost (with age)", "pooled_xgboost_no_age", "pooled_xgboost"),
    ("per_repo_xgboost_small vs random", "per_repo_xgboost_small", "random"),
    ("per_repo_xgboost_small vs nloc_only", "per_repo_xgboost_small", "nloc_only"),
)

REPORT_METRIC_KEYS: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "precision_at_5",
    "lift_at_10",
    "recall_at_20_loc",
)


@dataclass(frozen=True)
class LeaveOneRepoSplit:
    """Strictly time-bounded train/test splits for one held-out repository."""

    repo: str
    first_test_cutoff: str
    test_df: pd.DataFrame
    train_pooled: pd.DataFrame
    train_own: pd.DataFrame
    train_pooled_own: pd.DataFrame
    total_cutoffs: int = 0
    test_cutoffs: int = 0
    valid_cutoffs: int = 0
    test_positives: int = 0
    status: str = "ok"


def split_leave_one_repo_out(
    df: pd.DataFrame,
    held_out_repo: str,
    window_days: int = 90,
    min_test_positives: int = MIN_TEST_POSITIVES,
    min_test_cutoffs: int = MIN_TEST_CUTOFFS,
    max_test_fraction: float = MAX_TEST_FRACTION,
    label_col: str = "label",
    test_label_col: str | None = None,
) -> LeaveOneRepoSplit:
    """Split df for held_out_repo with strict temporal isolation before its first test cutoff."""
    if df.empty:
        raise ValueError("Pooled dataset is empty")
    if "repo" not in df.columns:
        raise ValueError("Pooled dataset must contain a 'repo' column")
    eff_test_col = test_label_col or label_col
    for col in (label_col, eff_test_col):
        if col not in df.columns:
            raise KeyError(f"Label column {col!r} not found in dataset columns")

    repo_df = df[df["repo"] == held_out_repo].copy()
    if repo_df.empty:
        raise ValueError(f"Repository {held_out_repo!r} not found in dataset")

    unique_cutoffs = sorted(
        repo_df["cutoff"].astype(str).unique(),
        key=lambda c: pd.Timestamp(c),
    )
    plan = resolve_holdout_plan(
        df=repo_df,
        unique_cutoffs=unique_cutoffs,
        n_test_cutoffs="auto",
        min_test_positives=min_test_positives,
        min_test_cutoffs=min_test_cutoffs,
        max_test_fraction=max_test_fraction,
        label_col=eff_test_col,
    )
    n_test = int(plan["test_cutoffs"])
    test_cutoffs = unique_cutoffs[-n_test:]
    first_test_cutoff = test_cutoffs[0]
    first_test_dt = pd.Timestamp(first_test_cutoff)
    purge_limit = first_test_dt - pd.Timedelta(days=window_days)

    test_df = repo_df[repo_df["cutoff"].astype(str).isin(test_cutoffs)].copy()
    if eff_test_col != "label":
        test_df["label"] = test_df[eff_test_col].astype(int)

    # Other repos: strictly before held-out repo's first test cutoff.
    other_df = df[df["repo"] != held_out_repo]
    other_cutoffs = pd.to_datetime(other_df["cutoff"])
    train_pooled = other_df[other_cutoffs < first_test_dt].copy()
    if label_col != "label":
        train_pooled["label"] = train_pooled[label_col].astype(int)

    # Held-out repo's own history: strictly pre-test and purged across its label window.
    own_pre_cutoffs = [c for c in unique_cutoffs[:-n_test] if pd.Timestamp(c) <= purge_limit]
    train_own = repo_df[repo_df["cutoff"].astype(str).isin(own_pre_cutoffs)].copy()
    if label_col != "label":
        train_own["label"] = train_own[label_col].astype(int)
    train_pooled_own = pd.concat([train_pooled, train_own], ignore_index=True)

    return LeaveOneRepoSplit(
        repo=held_out_repo,
        first_test_cutoff=first_test_cutoff,
        test_df=test_df,
        train_pooled=train_pooled,
        train_own=train_own,
        train_pooled_own=train_pooled_own,
        total_cutoffs=int(plan["total_cutoffs"]),
        test_cutoffs=int(plan["test_cutoffs"]),
        valid_cutoffs=int(plan["valid_cutoffs"]),
        test_positives=int(plan["test_positives"]),
        status=str(plan["status"]),
    )


def _fit_and_predict_regime(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    prefix: str,
    scores: dict[str, np.ndarray],
) -> None:
    """Fit logistic, xgboost, and xgboost_small with and without file_age_days."""
    no_age_features = [f for f in FEATURES if f != "file_age_days"]
    has_two_classes = not train_df.empty and train_df["label"].nunique() >= 2
    fallback_rate = float(train_df["label"].mean()) if not train_df.empty else 0.0

    configs: tuple[tuple[str, str, Sequence[str]], ...] = (
        ("logistic", "", FEATURES),
        ("logistic", "_no_age", no_age_features),
        ("xgboost", "", FEATURES),
        ("xgboost", "_no_age", no_age_features),
        ("xgboost_small", "", FEATURES),
        ("xgboost_small", "_no_age", no_age_features),
    )
    for algo, age_suffix, cols in configs:
        model_key = f"{prefix}_{algo}{age_suffix}"
        if not has_two_classes:
            scores[model_key] = np.full(len(test_df), fallback_rate, dtype=float)
            continue
        if algo == "logistic":
            model = _fit_logistic_regression(train_df, feature_names=cols)
            scores[model_key] = model.predict_proba(test_df[list(cols)])[:, 1]
        else:
            model = fit_xgb(train_df, variant=algo, feature_names=cols)
            scores[model_key] = model.predict_proba(test_df[list(cols)])[:, 1]


def score_leave_one_repo_split(
    split: LeaveOneRepoSplit,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Score baselines plus per-repo, pooled, and pooled+own models on split.test_df."""
    rng = np.random.default_rng(seed)
    test_df = split.test_df
    scores: dict[str, np.ndarray] = {
        "random": rng.random(len(test_df)),
        "churn_only": np.nan_to_num(test_df["churn"].to_numpy(dtype=float), nan=0.0),
        "nloc_only": np.nan_to_num(test_df["nloc"].to_numpy(dtype=float), nan=0.0),
        "churn_density": np.nan_to_num(test_df["churn_per_nloc"].to_numpy(dtype=float), nan=0.0),
    }
    _fit_and_predict_regime(split.train_own, test_df, "per_repo", scores)
    _fit_and_predict_regime(split.train_pooled, test_df, "pooled", scores)
    _fit_and_predict_regime(split.train_pooled_own, test_df, "pooled_own", scores)
    return scores


def _fast_roc_auc_batch(yb: np.ndarray, sb_mat: np.ndarray) -> np.ndarray:
    """Compute exact Mann-Whitney ROC-AUC with average tie ranks across all rows of sb_mat."""
    n_pos = int(yb.sum())
    n_neg = len(yb) - n_pos
    pos_mask = yb == 1
    ranks = rankdata(sb_mat, method="average", axis=1)
    pos_rank_sum = ranks[:, pos_mask].sum(axis=1)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _fast_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact sklearn-equivalent average precision handling tied scores."""
    n_pos = int(y_true.sum())
    order = np.argsort(-y_score, kind="mergesort")
    y_ord = y_true[order]
    s_ord = y_score[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_ord)), len(s_ord) - 1]
    tps = np.cumsum(y_ord)[distinct]
    total = distinct + 1
    precision = tps / total
    delta_tps = np.diff(np.r_[0, tps])
    return float(np.sum((delta_tps / n_pos) * precision))


def _summarize_repo_scores(
    test_df: pd.DataFrame,
    model_scores: dict[str, np.ndarray],
    repo_name: str,
    status: str = "ok",
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute per-repo metrics with 95% cutoff-cluster bootstrap CIs and per-cutoff AUCs."""
    all_cutoffs = sorted(test_df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    cutoff_arr = test_df["cutoff"].astype(str).to_numpy()
    y_all = test_df["label"].to_numpy(dtype=int)

    cutoff_masks = [cutoff_arr == c for c in all_cutoffs]
    y_by_cutoff = [y_all[m] for m in cutoff_masks]
    pos_cutoff_indices = [i for i, yc in enumerate(y_by_cutoff) if yc.sum() >= 1]
    pos_cutoffs = [all_cutoffs[i] for i in pos_cutoff_indices]
    valid_cutoffs = count_valid_cutoffs(test_df, all_cutoffs)
    test_positives = int(y_all.sum())

    support: dict[str, Any] = {
        "n_cutoffs": len(all_cutoffs),
        "test_cutoffs": len(all_cutoffs),
        "valid_cutoffs": valid_cutoffs,
        "test_positives": test_positives,
        "status": status,
        "n_positive_cutoffs": len(pos_cutoffs),
        "n_rows": int(len(test_df)),
        "n_positives": test_positives,
    }

    score_mat = np.vstack(
        [np.nan_to_num(model_scores[m], nan=0.0) for m in POOLED_MODEL_ORDER]
    )
    scores_by_cutoff = [score_mat[:, m] for m in cutoff_masks]

    # Precompute bootstrap cluster draws once across all models for speed.
    rng = np.random.default_rng(seed)
    n_all = len(all_cutoffs)
    n_pos = len(pos_cutoffs)
    all_draws = (
        rng.integers(0, n_all, size=(n_bootstraps, n_all))
        if n_all > 0 and n_bootstraps > 0
        else np.empty((0, 0), dtype=int)
    )
    pos_draws = (
        rng.integers(0, n_pos, size=(n_bootstraps, n_pos))
        if n_pos > 0 and n_bootstraps > 0
        else np.empty((0, 0), dtype=int)
    )

    n_models = len(POOLED_MODEL_ORDER)
    roc_boot: list[list[float]] = [[] for _ in range(n_models)]
    pr_boot: list[list[float]] = [[] for _ in range(n_models)]
    for draw_idx in all_draws:
        yb = np.concatenate([y_by_cutoff[i] for i in draw_idx])
        if len(np.unique(yb)) < 2:
            continue
        sb_mat = np.concatenate([scores_by_cutoff[i] for i in draw_idx], axis=1)
        aucs = _fast_roc_auc_batch(yb, sb_mat)
        for m_idx in range(n_models):
            roc_boot[m_idx].append(float(aucs[m_idx]))
            pr_boot[m_idx].append(_fast_pr_auc(yb, sb_mat[m_idx]))

    summary_rows: list[dict[str, Any]] = []
    cutoff_auc_rows: list[dict[str, Any]] = []

    for m_idx, model_name in enumerate(POOLED_MODEL_ORDER):
        s_all = model_scores[model_name]
        pooled_metrics = evaluate_scores(y_all, s_all, warn_single_class=False)

        rank_vals_p5: list[float] = []
        rank_vals_lift: list[float] = []
        rank_vals_effort: list[float] = []
        for c_idx, c_name in enumerate(all_cutoffs):
            y_c = y_by_cutoff[c_idx]
            s_c = scores_by_cutoff[c_idx][m_idx]
            c_auc = evaluate_scores(y_c, s_c, warn_single_class=False)["roc_auc"]
            cutoff_auc_rows.append(
                {
                    "repo": repo_name,
                    "cutoff": c_name,
                    "model": model_name,
                    "roc_auc": float(c_auc),
                }
            )
            if y_c.sum() >= 1:
                rank_df = test_df.loc[cutoff_masks[c_idx], ["nloc", "label"]].copy()
                rank_df["_score"] = s_c
                rm = evaluate_cutoff_ranking(rank_df, "_score")
                rank_vals_p5.append(rm["precision_at_5"])
                rank_vals_lift.append(rm["lift_at_10"])
                rank_vals_effort.append(rm["recall_at_20_loc"])

        row: dict[str, Any] = {
            "repo": repo_name,
            "model": model_name,
            "roc_auc": pooled_metrics["roc_auc"],
            "pr_auc": pooled_metrics["pr_auc"],
            "test_cutoffs": len(all_cutoffs),
            "valid_cutoffs": valid_cutoffs,
            "test_positives": test_positives,
            "status": status,
        }
        for key, samples in (("roc_auc", roc_boot[m_idx]), ("pr_auc", pr_boot[m_idx])):
            lo, hi = np.percentile(samples, [2.5, 97.5]) if samples else (float("nan"), float("nan"))
            row[f"{key}_ci_low"] = float(lo)
            row[f"{key}_ci_high"] = float(hi)

        rank_arrays = {
            "precision_at_5": np.asarray(rank_vals_p5, dtype=float),
            "lift_at_10": np.asarray(rank_vals_lift, dtype=float),
            "recall_at_20_loc": np.asarray(rank_vals_effort, dtype=float),
        }
        for key, vals_arr in rank_arrays.items():
            row[key] = float(np.nanmean(vals_arr)) if len(vals_arr) else float("nan")
            if len(pos_draws) > 0 and len(vals_arr) > 0:
                boot_means = np.nanmean(vals_arr[pos_draws], axis=1)
                finite = boot_means[np.isfinite(boot_means)]
                lo, hi = (
                    np.percentile(finite, [2.5, 97.5])
                    if len(finite)
                    else (float("nan"), float("nan"))
                )
            else:
                lo, hi = float("nan"), float("nan")
            row[f"{key}_ci_low"] = float(lo)
            row[f"{key}_ci_high"] = float(hi)

        summary_rows.append(row)

    return pd.DataFrame(summary_rows), pd.DataFrame(cutoff_auc_rows), support


def _compute_paired_table(
    cutoff_aucs: pd.DataFrame,
    key_col: str = "cutoff",
    n_boot: int = 2000,
    seed: int = 0,
    valid_cutoffs_override: int | None = None,
) -> list[dict[str, Any]]:
    """Compute paired per-cutoff ROC-AUC bootstrap comparisons for all 4 pairs."""
    if cutoff_aucs.empty:
        return [
            {
                "label": label,
                "model_a": model_a,
                "model_b": model_b,
                "mean_diff": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "excludes_zero": False,
                "direction": "not significant",
                "n_cutoffs": 0,
                "valid_cutoffs": 0 if valid_cutoffs_override is None else int(valid_cutoffs_override),
            }
            for label, model_a, model_b in POOLED_PAIRED_COMPARISONS
        ]

    results: list[dict[str, Any]] = []
    for label, model_a, model_b in POOLED_PAIRED_COMPARISONS:
        sub_a = cutoff_aucs[cutoff_aucs["model"] == model_a]
        sub_b = cutoff_aucs[cutoff_aucs["model"] == model_b]
        map_a = dict(zip(sub_a[key_col].astype(str), sub_a["roc_auc"].astype(float)))
        map_b = dict(zip(sub_b[key_col].astype(str), sub_b["roc_auc"].astype(float)))
        diff = paired_bootstrap_diff(map_a, map_b, n_boot=n_boot, seed=seed)
        valid_c = (
            int(valid_cutoffs_override)
            if valid_cutoffs_override is not None
            else int(diff["n_cutoffs"])
        )
        results.append(
            {
                "label": label,
                "name": label,
                "model_a": model_a,
                "model_b": model_b,
                **diff,
                "direction": direction_label(diff.get("ci_low"), diff.get("ci_high")),
                "valid_cutoffs": valid_c,
            }
        )
    return results


def _format_paired_line(
    item: dict[str, Any],
    min_valid_cutoffs: int = MIN_TEST_CUTOFFS,
) -> str:
    """Format one paired comparison line with direction; suppress interval when valid_cutoffs < min_valid_cutoffs."""
    label = item["label"]
    n_valid = int(item.get("valid_cutoffs", item["n_cutoffs"]))
    n_cut = int(item["n_cutoffs"])
    mean_diff = item["mean_diff"]
    lo = item["ci_low"]
    hi = item["ci_high"]
    if n_valid < min_valid_cutoffs or not np.isfinite(mean_diff):
        return f"{label}: insufficient (n={n_valid})"
    direction = item.get("direction") or direction_label(lo, hi)
    ans = "yes" if item["excludes_zero"] else "no"
    return (
        f"{label}: mean diff {mean_diff:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] "
        f"-> {direction} (interval excludes 0? {ans}, n={n_cut})"
    )


def _compute_macro_summary(combined_summary: pd.DataFrame) -> pd.DataFrame:
    """Compute macro averages across the models in POOLED_MODEL_ORDER."""
    macro_rows: list[dict[str, Any]] = []
    for model_name in POOLED_MODEL_ORDER:
        if combined_summary.empty:
            sub = pd.DataFrame()
        else:
            sub = combined_summary[combined_summary["model"] == model_name]
        macro_rows.append(
            {
                "model": model_name,
                "macro_roc_auc": float(sub["roc_auc"].mean()) if not sub.empty else float("nan"),
                "macro_pr_auc": float(sub["pr_auc"].mean()) if not sub.empty else float("nan"),
                "macro_P@5": float(sub["precision_at_5"].mean()) if not sub.empty else float("nan"),
                "macro_lift@10%": float(sub["lift_at_10"].mean()) if not sub.empty else float("nan"),
                "macro_recall@20%LOC": float(sub["recall_at_20_loc"].mean()) if not sub.empty else float("nan"),
            }
        )
    return pd.DataFrame(macro_rows)


def evaluate_leave_one_repo_out(
    df: pd.DataFrame,
    repos: Sequence[str] | None = None,
    window_days: int = 90,
    min_test_positives: int = MIN_TEST_POSITIVES,
    min_test_cutoffs: int = MIN_TEST_CUTOFFS,
    max_test_fraction: float = MAX_TEST_FRACTION,
    n_bootstraps: int = 1000,
    seed: int = 42,
    label_col: str = "label",
    test_label_col: str | None = None,
) -> dict[str, Any]:
    """Run LORO evaluation across repos and return per-repo, macro (with/without insufficient), and paired summaries."""
    repo_list = list(repos) if repos is not None else sorted(df["repo"].astype(str).unique())

    per_repo_summaries: dict[str, pd.DataFrame] = {}
    per_repo_supports: dict[str, dict[str, Any]] = {}
    per_repo_paired: dict[str, list[dict[str, Any]]] = {}
    all_cutoff_aucs: list[pd.DataFrame] = []
    status_rows: list[dict[str, Any]] = []

    for idx, repo_name in enumerate(repo_list, start=1):
        logger.info("[%d/%d] Evaluating held-out repo %s...", idx, len(repo_list), repo_name)
        split = split_leave_one_repo_out(
            df,
            held_out_repo=repo_name,
            window_days=window_days,
            min_test_positives=min_test_positives,
            min_test_cutoffs=min_test_cutoffs,
            max_test_fraction=max_test_fraction,
            label_col=label_col,
            test_label_col=test_label_col,
        )
        scores = score_leave_one_repo_split(split, seed=seed + idx - 1)
        summary_df, cutoff_aucs, support = _summarize_repo_scores(
            split.test_df,
            scores,
            repo_name=repo_name,
            status=split.status,
            n_bootstraps=n_bootstraps,
            seed=seed + (idx - 1) * 100,
        )
        support["total_cutoffs"] = split.total_cutoffs
        support["first_test_cutoff"] = split.first_test_cutoff
        support["train_pooled_rows"] = int(len(split.train_pooled))
        support["train_own_rows"] = int(len(split.train_own))

        per_repo_summaries[repo_name] = summary_df
        per_repo_supports[repo_name] = support
        per_repo_paired[repo_name] = _compute_paired_table(
            cutoff_aucs,
            key_col="cutoff",
            valid_cutoffs_override=int(support["valid_cutoffs"]),
        )
        status_rows.append(
            {
                "repo": repo_name,
                "cutoffs": split.total_cutoffs,
                "test_cutoffs": int(support["test_cutoffs"]),
                "valid_cutoffs": int(support["valid_cutoffs"]),
                "test_positives": int(support["test_positives"]),
                "status": str(support["status"]),
            }
        )

        tagged_aucs = cutoff_aucs.copy()
        tagged_aucs["repo_cutoff"] = (
            tagged_aucs["repo"].astype(str) + "::" + tagged_aucs["cutoff"].astype(str)
        )
        all_cutoff_aucs.append(tagged_aucs)

    repo_status_df = pd.DataFrame(status_rows)
    ok_repos = [r for r in repo_list if per_repo_supports[r]["status"] == "ok"]
    ok_repo_set = set(ok_repos)

    combined_summary_all = pd.concat(per_repo_summaries.values(), ignore_index=True)
    combined_summary_ok = (
        pd.concat([per_repo_summaries[r] for r in ok_repos], ignore_index=True)
        if ok_repos
        else pd.DataFrame()
    )
    combined_cutoffs_all = pd.concat(all_cutoff_aucs, ignore_index=True)
    combined_cutoffs_ok = (
        combined_cutoffs_all[combined_cutoffs_all["repo"].isin(ok_repo_set)]
        if ok_repos
        else pd.DataFrame()
    )

    overall_paired = _compute_paired_table(combined_cutoffs_ok, key_col="repo_cutoff")
    overall_paired_all = _compute_paired_table(combined_cutoffs_all, key_col="repo_cutoff")

    macro_summary = _compute_macro_summary(combined_summary_ok)
    macro_summary_all = _compute_macro_summary(combined_summary_all)

    return {
        "repos": repo_list,
        "ok_repos": ok_repos,
        "repo_status_table": repo_status_df,
        "per_repo_summaries": per_repo_summaries,
        "per_repo_supports": per_repo_supports,
        "per_repo_paired": per_repo_paired,
        "combined_cutoffs": combined_cutoffs_ok,
        "combined_cutoffs_all": combined_cutoffs_all,
        "macro_summary": macro_summary,
        "macro_summary_all": macro_summary_all,
        "overall_paired": overall_paired,
        "overall_paired_all": overall_paired_all,
    }


def run_pooled_sanity_checks_with_data(
    df: pd.DataFrame,
    sanity_repo: str = "requests",
    window_days: int = 90,
    min_test_positives: int = 30,
    n_seeds: int = 30,
) -> tuple[list[str], dict[str, Any]]:
    """Run 30-seed label-permutation null and split-integrity checks and return lines + raw dicts."""
    split = split_leave_one_repo_out(
        df,
        held_out_repo=sanity_repo,
        window_days=window_days,
        min_test_positives=min_test_positives,
    )
    train_df = split.train_pooled
    test_df = split.test_df
    lines: list[str] = [
        f"Sanity target: held-out `{sanity_repo}` (train_pooled={len(train_df)}, test={len(test_df)})"
    ]
    null_res: dict[str, Any] = {"target_repo": sanity_repo, "status": "SKIPPED"}

    if test_df["label"].nunique() < 2:
        lines.append(
            "Label-permutation null check (30 shuffles): SKIPPED (test set has only one class)"
        )
    else:
        null_res = shuffled_label_check(
            train_df,
            test_df,
            lambda: build_xgb_classifier(train_df, variant="xgboost", feature_names=FEATURES),
            FEATURES,
            n_seeds=n_seeds,
        )
        null_res["target_repo"] = sanity_repo
        lines.append(
            f"Label-permutation null check ({n_seeds} shuffles): "
            f"real_auc {null_res['real_auc']:.3f} mean {null_res['mean']:.3f} "
            f"sd {null_res['sd']:.3f} max {null_res['max']:.3f} "
            f"p={null_res['p_value']:.4f} -> {null_res['status']}"
        )

    split_res = split_integrity_check(
        train_df,
        test_df,
        lambda: build_xgb_classifier(train_df, variant="xgboost", feature_names=FEATURES),
        FEATURES,
        n_seeds=n_seeds,
    )
    split_res["target_repo"] = sanity_repo
    if split_res["status"] == "SKIPPED":
        lines.append(f"Split integrity check ({n_seeds} shuffles): SKIPPED (only one class overall)")
    else:
        lines.append(
            f"Split integrity check ({n_seeds} shuffles): "
            f"mean {split_res['mean']:.3f} sd {split_res['sd']:.3f} "
            f"max {split_res['max']:.3f} -> {split_res['status']}"
        )
    return lines, {"null_check": null_res, "split_integrity": split_res}


def run_pooled_sanity_checks(
    df: pd.DataFrame,
    sanity_repo: str = "requests",
    window_days: int = 90,
    min_test_positives: int = 30,
    n_seeds: int = 30,
) -> list[str]:
    """Run 30-seed label-permutation null and split-integrity checks on one LORO split."""
    lines, _ = run_pooled_sanity_checks_with_data(
        df=df,
        sanity_repo=sanity_repo,
        window_days=window_days,
        min_test_positives=min_test_positives,
        n_seeds=n_seeds,
    )
    return lines


def select_pooled_final_features(
    macro_summary: pd.DataFrame,
    overall_paired: Sequence[dict[str, Any]],
) -> tuple[list[str], str]:
    """Drop file_age_days unless dropping loses > 0.01 macro ROC-AUC with CI excluding 0."""
    by_model = macro_summary.set_index("model")
    auc_with = float(by_model.loc["pooled_xgboost", "macro_roc_auc"])
    auc_no = float(by_model.loc["pooled_xgboost_no_age", "macro_roc_auc"])
    drop_loss = auc_with - auc_no

    age_comp = next(
        (
            item
            for item in overall_paired
            if item["model_a"] == "pooled_xgboost_no_age" and item["model_b"] == "pooled_xgboost"
        ),
        None,
    )
    ci_excludes_zero = bool(age_comp["excludes_zero"]) if age_comp is not None else False
    if drop_loss > 0.01 and ci_excludes_zero:
        return (
            list(FEATURES),
            f"Kept file_age_days (dropping lost {drop_loss:.3f} > 0.010 macro ROC-AUC and CI excluded 0).",
        )
    return (
        [f for f in FEATURES if f != "file_age_days"],
        f"Dropped file_age_days (macro ROC-AUC diff {auc_no - auc_with:+.3f}; "
        f"loss={drop_loss:.3f}, CI excludes 0={ci_excludes_zero}).",
    )


def save_pooled_model(
    df: pd.DataFrame,
    feature_names: Sequence[str],
    results: dict[str, Any],
    model_dir: Path = Path("data/models"),
    name: str = "pooled",
    label_col: str = "label",
) -> tuple[Path, Path]:
    """Fit final xgboost on all rows of all repos and save pooled.json + pooled_meta.json."""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{name}.json"
    meta_path = model_dir / f"{name}_meta.json"

    df_fit = df.copy()
    if label_col != "label":
        df_fit["label"] = df_fit[label_col].astype(int)
    active_features = list(feature_names)
    final_model = fit_xgb(df_fit, variant="xgboost", feature_names=active_features)
    final_model.save_model(str(model_path))

    cutoffs = sorted(df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    n_pos = int(df["label"].sum())
    meta = {
        "name": name,
        "model_variant": "xgboost",
        "features": active_features,
        "repos": results["repos"],
        "cutoff_range": {
            "first_cutoff": cutoffs[0],
            "last_cutoff": cutoffs[-1],
            "n_cutoffs": len(cutoffs),
        },
        "n_rows": int(len(df)),
        "n_positives": n_pos,
        "positive_rate": n_pos / len(df) if len(df) else 0.0,
        "label_config_hash": label_config_hash(),
        "macro_summary": results["macro_summary"].to_dict(orient="records"),
        "overall_paired_comparisons": results["overall_paired"],
    }
    meta_path.write_text(json.dumps(_clean_json_value(meta), indent=2), encoding="utf-8")
    return model_path, meta_path


def _fmt_val_ci(val: float, lo: float, hi: float) -> str:
    if not np.isfinite(val):
        return "nan"
    ci_str = f"[{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) and np.isfinite(hi) else "[nan, nan]"
    return f"{val:.3f} {ci_str}"


def format_repo_table(summary_df: pd.DataFrame) -> str:
    """Format one held-out repo metric table with 95% bootstrap CIs and split status."""
    rows = []
    for _, r in summary_df.iterrows():
        entry: dict[str, Any] = {
            "model": str(r["model"]),
            "ROC-AUC": _fmt_val_ci(r["roc_auc"], r["roc_auc_ci_low"], r["roc_auc_ci_high"]),
            "PR-AUC": _fmt_val_ci(r["pr_auc"], r["pr_auc_ci_low"], r["pr_auc_ci_high"]),
            "P@5": _fmt_val_ci(r["precision_at_5"], r["precision_at_5_ci_low"], r["precision_at_5_ci_high"]),
            "lift@10%": _fmt_val_ci(r["lift_at_10"], r["lift_at_10_ci_low"], r["lift_at_10_ci_high"]),
            "recall@20%LOC": _fmt_val_ci(
                r["recall_at_20_loc"],
                r["recall_at_20_loc_ci_low"],
                r["recall_at_20_loc_ci_high"],
            ),
        }
        for extra_col in ("test_cutoffs", "valid_cutoffs", "test_positives", "status"):
            if extra_col in summary_df.columns:
                entry[extra_col] = r[extra_col]
        rows.append(entry)
    return pd.DataFrame(rows).to_string(index=False)


def format_repo_status_table(repo_status_df: pd.DataFrame) -> str:
    """Format per-repo cutoff sufficiency status table."""
    return repo_status_df.to_string(index=False)


def format_macro_table(macro_df: pd.DataFrame) -> str:
    """Format macro-average summary table."""
    return macro_df.to_string(index=False, float_format=lambda v: f"{v:.3f}")


def write_pooled_report(
    report_path: Path,
    dataset_csv: Path,
    df: pd.DataFrame,
    results: dict[str, Any],
    sanity_lines: Sequence[str] | None = None,
    feature_decision: str | None = None,
    sanity_data: dict[str, Any] | None = None,
) -> Path:
    """Write the complete Leave-One-Repo-Out evaluation report to markdown and docs/results/pooled.json."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    total_pos = int(df["label"].sum())
    pos_rate = (total_pos / len(df) * 100.0) if len(df) else 0.0
    ok_repos = list(results.get("ok_repos", []))
    excluded_repos = [r for r in results["repos"] if r not in set(ok_repos)]
    lines = [
        "# CodeRisk AI Pooled Leave-One-Repo-Out Evaluation",
        "",
        f"- **Dataset:** `{dataset_csv}`",
        f"- **Repos ({len(results['repos'])}):** {', '.join(results['repos'])}",
        f"- **OK repos ({len(ok_repos)}):** {', '.join(ok_repos) if ok_repos else 'none'} | **Insufficient repos ({len(excluded_repos)}):** {', '.join(excluded_repos) if excluded_repos else 'none'}",
        f"- **Rows:** {len(df)} | **Positives:** {total_pos} ({pos_rate:.2f}%)",
        f"- **Label config hash:** `{label_config_hash()}`",
        f"- **Git commit:** `{_get_git_commit_hash(Path.cwd())}`",
    ]
    if feature_decision:
        lines.append(f"- **Final feature set decision:** {feature_decision}")

    if "repo_status_table" in results and not results["repo_status_table"].empty:
        lines.extend(
            [
                "",
                "## Held-Out Repo Sufficiency Summary",
                "",
                "```text",
                format_repo_status_table(results["repo_status_table"]),
                "```",
            ]
        )

    lines.extend(
        [
            "",
            f"## Macro-Average Summary Across Held-Out Repos (status=ok only, n={len(ok_repos)})",
            "",
            "```text",
            format_macro_table(results["macro_summary"]),
            "```",
            "",
            f"## Macro-Average Summary Across All Held-Out Repos (including insufficient, n={len(results['repos'])})",
            "",
            "```text",
            format_macro_table(results["macro_summary_all"]),
            "```",
            "",
            f"## Overall Paired Per-Cutoff ROC-AUC Comparisons — status=ok only (2000 bootstraps, n={len(ok_repos)} repos)",
            "",
        ]
    )
    for item in results["overall_paired"]:
        lines.append(f"- `{_format_paired_line(item)}`")
    lines.extend(
        [
            "",
            f"## Overall Paired Per-Cutoff ROC-AUC Comparisons — all repos including insufficient (2000 bootstraps, n={len(results['repos'])} repos)",
            "",
        ]
    )
    for item in results["overall_paired_all"]:
        lines.append(f"- `{_format_paired_line(item)}`")
    lines.append("")

    if sanity_lines:
        lines.append("## Sanity checks")
        lines.append("")
        for s_line in sanity_lines:
            lines.append(f"- `{s_line}`")
        lines.append("")

    for repo_name in results["repos"]:
        supp = results["per_repo_supports"][repo_name]
        lines.extend(
            [
                f"## Held-Out Repo: `{repo_name}`",
                "",
                f"- test_cutoffs={supp['test_cutoffs']} | valid_cutoffs={supp['valid_cutoffs']} | "
                f"test_positives={supp['test_positives']} | status={supp['status']} | "
                f"first `{supp['first_test_cutoff']}` | rows={supp['n_rows']} | "
                f"train_pooled={supp['train_pooled_rows']} | train_own={supp['train_own_rows']}",
                "",
                "```text",
                format_repo_table(results["per_repo_summaries"][repo_name]),
                "```",
                "",
                "Paired per-cutoff ROC-AUC comparisons:",
                "",
            ]
        )
        for item in results["per_repo_paired"][repo_name]:
            lines.append(f"- `{_format_paired_line(item)}`")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")

    git_hash = _get_git_commit_hash(Path.cwd())
    repos_payload: list[dict[str, Any]] = []
    if "repo_status_table" in results and not results["repo_status_table"].empty:
        for _, r in results["repo_status_table"].iterrows():
            repos_payload.append(
                {
                    "name": str(r["repo"]),
                    "cutoffs": int(r["cutoffs"]),
                    "test_cutoffs": int(r["test_cutoffs"]),
                    "valid_cutoffs": int(r["valid_cutoffs"]),
                    "positives": int(r["test_positives"]),
                    "status": str(r["status"]),
                }
            )
    else:
        for repo_name in results["repos"]:
            supp = results["per_repo_supports"][repo_name]
            repos_payload.append(
                {
                    "name": repo_name,
                    "cutoffs": supp.get("total_cutoffs"),
                    "test_cutoffs": int(supp["test_cutoffs"]),
                    "valid_cutoffs": int(supp["valid_cutoffs"]),
                    "positives": int(supp["test_positives"]),
                    "status": str(supp["status"]),
                }
            )

    macro_ok_dict = {
        str(r["model"]): dict(r) for _, r in results["macro_summary"].iterrows()
    }
    macro_all_dict = {
        str(r["model"]): dict(r) for _, r in results["macro_summary_all"].iterrows()
    }
    per_repo_dict = {
        repo_name: {
            str(r["model"]): dict(r)
            for _, r in results["per_repo_summaries"][repo_name].iterrows()
        }
        for repo_name in results["repos"]
    }
    def _to_comp_rows(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "name": str(item.get("name") or item["label"]),
                "model_a": item["model_a"],
                "model_b": item["model_b"],
                "mean_diff": item["mean_diff"],
                "ci_low": item["ci_low"],
                "ci_high": item["ci_high"],
                "excludes_zero": bool(item.get("excludes_zero", False))
                if int(item.get("valid_cutoffs", item.get("n_cutoffs", 0))) >= MIN_TEST_CUTOFFS
                else False,
                "direction": (
                    item.get("direction") or direction_label(item.get("ci_low"), item.get("ci_high"))
                )
                if int(item.get("valid_cutoffs", item.get("n_cutoffs", 0))) >= MIN_TEST_CUTOFFS
                else "not significant",
                "n_cutoffs": int(item.get("n_cutoffs", 0)),
            }
            for item in items
        ]

    comp_rows = _to_comp_rows(results["overall_paired"])
    comp_all_rows = _to_comp_rows(results.get("overall_paired_all", []))
    json_payload = build_standard_report_payload(
        report_name="pooled",
        git_commit=git_hash,
        repos=repos_payload,
        metrics={
            "macro_ok": macro_ok_dict,
            "macro_all": macro_all_dict,
            "per_repo": per_repo_dict,
        },
        comparisons=comp_rows,
        sanity=sanity_data or {"null_check": {}, "split_integrity": {}},
        extra={
            "comparisons_all": comp_all_rows,
            "feature_decision": feature_decision,
            "ok_repos": ok_repos,
            "n_rows": len(df),
            "n_positives": total_pos,
        },
    )
    write_standard_report_json(resolve_results_json_path(report_path, "pooled"), json_payload)
    return report_path


def diagnose_holdout(
    df: pd.DataFrame,
    repo_name: str,
    window_days: int = 90,
    min_test_positives: int = MIN_TEST_POSITIVES,
    min_test_cutoffs: int = MIN_TEST_CUTOFFS,
    max_test_fraction: float = MAX_TEST_FRACTION,
) -> dict[str, Any]:
    """Diagnose holdout cutoff selection, purge count, single-class drops, and root cause for repo_name."""
    repo_df = df[df["repo"] == repo_name].copy()
    if repo_df.empty:
        raise ValueError(f"Repository {repo_name!r} not found in dataset")

    unique_cutoffs = sorted(
        repo_df["cutoff"].astype(str).unique(),
        key=lambda c: pd.Timestamp(c),
    )
    total_cutoffs = len(unique_cutoffs)
    positives_per_cutoff = [
        int(repo_df.loc[repo_df["cutoff"].astype(str) == c, "label"].sum()) for c in unique_cutoffs
    ]
    cap = max(1, min(total_cutoffs - 1, math.floor(total_cutoffs * max_test_fraction)))

    candidates: list[dict[str, Any]] = []
    running_pos = 0
    for k in range(1, cap + 1):
        c_date = unique_cutoffs[-k]
        c_pos = positives_per_cutoff[-k]
        running_pos += c_pos
        candidates.append({"k": k, "cutoff": c_date, "cutoff_positives": c_pos, "running_positives": running_pos})

    plan = resolve_holdout_plan(
        df=repo_df,
        unique_cutoffs=unique_cutoffs,
        n_test_cutoffs="auto",
        min_test_positives=min_test_positives,
        min_test_cutoffs=min_test_cutoffs,
        max_test_fraction=max_test_fraction,
    )
    n_test = int(plan["test_cutoffs"])
    valid_cutoffs = int(plan["valid_cutoffs"])
    single_class_drops = n_test - valid_cutoffs
    test_cutoffs = unique_cutoffs[-n_test:]
    first_test_dt = pd.Timestamp(test_cutoffs[0])
    purge_limit = first_test_dt - pd.Timedelta(days=window_days)
    n_purged = sum(1 for c in unique_cutoffs[:-n_test] if pd.Timestamp(c) > purge_limit)

    if positives_per_cutoff[-1] >= min_test_positives and n_test >= min_test_cutoffs:
        cause = (
            f"Cause: The previous auto rule had no minimum cutoff count and broke at k=1 as soon as running positives reached {min_test_positives} "
            f"({positives_per_cutoff[-1]} positives in {repo_name}'s final cutoff alone), so enforcing MIN_TEST_CUTOFFS={min_test_cutoffs} fixes this bug and yields "
            f"{n_test} test cutoffs ({valid_cutoffs} valid)."
        )
    elif plan["status"] == "insufficient":
        cause = (
            f"Cause: Even at the 40% cap ({cap} of {total_cutoffs} cutoffs, running positives={running_pos}), "
            f"the minimums (cutoffs>={min_test_cutoffs}, positives>={min_test_positives}) were not met, so status is 'insufficient' rather than a splitting bug."
        )
    else:
        cause = (
            f"Cause: Both MIN_TEST_CUTOFFS={min_test_cutoffs} and MIN_TEST_POSITIVES={min_test_positives} were met at k={n_test} "
            f"within the 40% cap ({cap}), with {single_class_drops} single-class test cutoff(s) excluded from valid_cutoffs ({valid_cutoffs})."
        )

    return {
        "repo": repo_name,
        "total_cutoffs": total_cutoffs,
        "positives_per_cutoff": positives_per_cutoff,
        "candidates": candidates,
        "max_cutoffs_cap": cap,
        "selected_test_cutoffs": n_test,
        "valid_cutoffs": valid_cutoffs,
        "single_class_dropped": single_class_drops,
        "test_positives": int(plan["test_positives"]),
        "status": str(plan["status"]),
        "purged_train_cutoffs": n_purged,
        "cause": cause,
    }


def build_diagnose_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `python -m backend.ml.pooled diagnose-holdout`."""
    parser = argparse.ArgumentParser(
        description="Diagnose auto holdout selection for a repository in pooled_dataset.csv."
    )
    parser.add_argument("subcommand", choices=("diagnose-holdout",))
    parser.add_argument("--repo", required=True, help="Repository name to diagnose.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/features/pooled_dataset.csv"),
        help="Path to pooled_dataset.csv (default: data/features/pooled_dataset.csv).",
    )
    parser.add_argument("--window", type=int, default=90)
    parser.add_argument("--min-test-positives", type=int, default=MIN_TEST_POSITIVES)
    parser.add_argument("--min-test-cutoffs", type=int, default=MIN_TEST_CUTOFFS)
    parser.add_argument("--keep-generated", action="store_true")
    return parser


def _run_diagnose_cli(argv: list[str]) -> int:
    """Execute diagnose-holdout subcommand and print structured diagnostic lines."""
    args = build_diagnose_parser().parse_args(argv)
    if not args.dataset.is_file():
        raise FileNotFoundError(f"Dataset CSV does not exist: {args.dataset}")
    df = pd.read_csv(args.dataset)
    if not args.keep_generated:
        df = drop_generated(df)

    diag = diagnose_holdout(
        df,
        repo_name=args.repo,
        window_days=args.window,
        min_test_positives=args.min_test_positives,
        min_test_cutoffs=args.min_test_cutoffs,
    )
    print(f"Repository: {diag['repo']}")
    print(f"Number of cutoffs: {diag['total_cutoffs']}")
    print(f"Positives per cutoff: {diag['positives_per_cutoff']}")
    print(f"40% cap (max_cutoffs): {diag['max_cutoffs_cap']}")
    print("Candidate test cutoffs from the end:")
    for cand in diag["candidates"]:
        print(
            f"  k={cand['k']:>2} | cutoff={cand['cutoff']} | "
            f"pos={cand['cutoff_positives']:>3} | running_positives={cand['running_positives']:>3}"
        )
    print(f"Train cutoffs removed by purge: {diag['purged_train_cutoffs']}")
    print(
        f"Selected holdout: test_cutoffs={diag['selected_test_cutoffs']}, "
        f"valid_cutoffs={diag['valid_cutoffs']}, test_positives={diag['test_positives']}, "
        f"status={diag['status']}"
    )
    print(f"Test cutoffs dropped for single class: {diag['single_class_dropped']}")
    print(diag["cause"])
    return 0


STRICT_RETEST_MODELS: tuple[str, ...] = (
    "xgboost_small",
    "logistic_regression",
    "nloc_only",
    "churn_only",
    "churn_density",
    "random",
)

STRICT_RETEST_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("xgboost_small vs nloc_only", "xgboost_small", "nloc_only"),
    ("logistic_regression vs nloc_only", "logistic_regression", "nloc_only"),
)

STRICT_WALKFORWARD_MODELS: tuple[str, ...] = (
    "xgboost_small",
    "logistic_regression",
    "nloc_only",
    "churn_only",
    "random",
)


def _select_strict_holdout_cutoffs(
    repo_df: pd.DataFrame,
    unique_cutoffs: list[str],
    min_test_positives: int = MIN_TEST_POSITIVES,
    min_valid_cutoffs: int = MIN_TEST_CUTOFFS,
    max_test_fraction: float = MAX_TEST_FRACTION,
    test_label_col: str = "label_strict",
) -> dict[str, Any]:
    """Pick smallest k within 40% cap meeting >=30 strict positives AND >=8 valid cutoffs."""
    total = len(unique_cutoffs)
    cap = max(1, min(total - 1, math.floor(total * max_test_fraction)))
    if cap < min_valid_cutoffs:
        chosen_k = cap
        test_cuts = unique_cutoffs[-chosen_k:]
        valid_c = count_valid_cutoffs(repo_df, test_cuts, label_col=test_label_col)
        pos_c = int(repo_df.loc[repo_df["cutoff"].astype(str).isin(test_cuts), test_label_col].sum())
        return {
            "total_cutoffs": total,
            "test_cutoffs": chosen_k,
            "valid_cutoffs": valid_c,
            "test_positives": pos_c,
            "status": "insufficient",
            "test_cutoffs_list": test_cuts,
        }

    for k in range(min_valid_cutoffs, cap + 1):
        test_cuts = unique_cutoffs[-k:]
        pos_c = int(repo_df.loc[repo_df["cutoff"].astype(str).isin(test_cuts), test_label_col].sum())
        if pos_c < min_test_positives:
            continue
        valid_c = count_valid_cutoffs(repo_df, test_cuts, label_col=test_label_col)
        if valid_c >= min_valid_cutoffs:
            return {
                "total_cutoffs": total,
                "test_cutoffs": k,
                "valid_cutoffs": valid_c,
                "test_positives": pos_c,
                "status": "ok",
                "test_cutoffs_list": test_cuts,
            }

    test_cuts = unique_cutoffs[-cap:]
    valid_c = count_valid_cutoffs(repo_df, test_cuts, label_col=test_label_col)
    pos_c = int(repo_df.loc[repo_df["cutoff"].astype(str).isin(test_cuts), test_label_col].sum())
    return {
        "total_cutoffs": total,
        "test_cutoffs": cap,
        "valid_cutoffs": valid_c,
        "test_positives": pos_c,
        "status": "insufficient",
        "test_cutoffs_list": test_cuts,
    }


def _score_strict_per_repo_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
    models: Sequence[str] = STRICT_RETEST_MODELS,
) -> dict[str, np.ndarray]:
    """Fit requested per-repo models on train_df and return score arrays for test_df."""
    rng = np.random.default_rng(seed)
    no_age_features = [f for f in FEATURES if f != "file_age_days"]
    scores: dict[str, np.ndarray] = {}
    if "random" in models:
        scores["random"] = rng.random(len(test_df))
    if "churn_only" in models:
        scores["churn_only"] = np.nan_to_num(test_df["churn"].to_numpy(dtype=float), nan=0.0)
    if "nloc_only" in models:
        scores["nloc_only"] = np.nan_to_num(test_df["nloc"].to_numpy(dtype=float), nan=0.0)
    if "churn_density" in models:
        scores["churn_density"] = np.nan_to_num(test_df["churn_per_nloc"].to_numpy(dtype=float), nan=0.0)

    has_two = not train_df.empty and train_df["label"].nunique() >= 2
    fallback = float(train_df["label"].mean()) if not train_df.empty else 0.0
    if "xgboost_small" in models:
        if not has_two:
            scores["xgboost_small"] = np.full(len(test_df), fallback, dtype=float)
        else:
            xgb_small = fit_xgb(train_df, variant="xgboost_small", feature_names=no_age_features)
            scores["xgboost_small"] = xgb_small.predict_proba(test_df[no_age_features])[:, 1]
    if "logistic_regression" in models:
        if not has_two:
            scores["logistic_regression"] = np.full(len(test_df), fallback, dtype=float)
        else:
            lr = _fit_logistic_regression(train_df, feature_names=FEATURES)
            scores["logistic_regression"] = lr.predict_proba(test_df[FEATURES])[:, 1]
    return scores


def _summarize_strict_repo_predictions(
    test_df: pd.DataFrame,
    scores: dict[str, np.ndarray],
    models: Sequence[str],
    repo_name: str,
    meta_fields: dict[str, Any],
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Compute per-repo metrics, cutoff-cluster CIs, paired cutoff AUCs, and aligned bootstrap draws."""
    all_cutoffs = sorted(test_df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    cutoff_arr = test_df["cutoff"].astype(str).to_numpy()
    y_all = test_df["label"].to_numpy(dtype=int)
    cutoff_masks = [cutoff_arr == c for c in all_cutoffs]
    y_by_cutoff = [y_all[m] for m in cutoff_masks]
    pos_cutoffs = [c for i, c in enumerate(all_cutoffs) if y_by_cutoff[i].sum() >= 1]
    rng = np.random.default_rng(seed)
    all_draws = rng.integers(0, len(all_cutoffs), size=(n_bootstraps, len(all_cutoffs)))
    pos_draws = (
        rng.integers(0, len(pos_cutoffs), size=(n_bootstraps, len(pos_cutoffs)))
        if pos_cutoffs
        else np.empty((0, 0), dtype=int)
    )

    rows: list[dict[str, Any]] = []
    cutoff_auc_rows: list[dict[str, Any]] = []
    boot_replicates: dict[str, dict[str, np.ndarray]] = {}

    for m_name in models:
        s_all = np.nan_to_num(scores[m_name], nan=0.0)
        pooled_m = evaluate_scores(y_all, s_all, warn_single_class=False)
        s_by_cut = [s_all[m] for m in cutoff_masks]

        roc_rep = np.full(n_bootstraps, np.nan, dtype=float)
        pr_rep = np.full(n_bootstraps, np.nan, dtype=float)
        for b_idx, draw in enumerate(all_draws):
            yb = np.concatenate([y_by_cutoff[i] for i in draw])
            if len(np.unique(yb)) < 2:
                continue
            sb = np.concatenate([s_by_cut[i] for i in draw])
            em = evaluate_scores(yb, sb, warn_single_class=False)
            roc_rep[b_idx] = em["roc_auc"]
            pr_rep[b_idx] = em["pr_auc"]

        p5_vals: list[float] = []
        lift_vals: list[float] = []
        for c_idx, c_name in enumerate(all_cutoffs):
            y_c = y_by_cutoff[c_idx]
            s_c = s_by_cut[c_idx]
            c_auc = evaluate_scores(y_c, s_c, warn_single_class=False)["roc_auc"]
            cutoff_auc_rows.append(
                {
                    "repo": repo_name,
                    "cutoff": c_name,
                    "repo_cutoff": f"{repo_name}::{c_name}",
                    "model": m_name,
                    "roc_auc": float(c_auc),
                }
            )
            if y_c.sum() >= 1:
                cdf = test_df.loc[cutoff_masks[c_idx], ["nloc", "label"]].copy()
                cdf["_score"] = s_c
                rm = evaluate_cutoff_ranking(cdf, "_score")
                p5_vals.append(rm["precision_at_5"])
                lift_vals.append(rm["lift_at_10"])

        p5_arr = np.asarray(p5_vals, dtype=float)
        lift_arr = np.asarray(lift_vals, dtype=float)
        p5_rep = (
            np.nanmean(p5_arr[pos_draws], axis=1)
            if len(pos_draws) > 0 and len(p5_arr) > 0
            else np.full(n_bootstraps, np.nan, dtype=float)
        )
        lift_rep = (
            np.nanmean(lift_arr[pos_draws], axis=1)
            if len(pos_draws) > 0 and len(lift_arr) > 0
            else np.full(n_bootstraps, np.nan, dtype=float)
        )
        boot_replicates[m_name] = {
            "roc_auc": roc_rep,
            "pr_auc": pr_rep,
            "precision_at_5": p5_rep,
            "lift_at_10": lift_rep,
        }

        def _ci(arr: np.ndarray) -> tuple[float, float]:
            fin = arr[np.isfinite(arr)]
            if len(fin) == 0:
                return float("nan"), float("nan")
            lo, hi = np.percentile(fin, [2.5, 97.5])
            return float(lo), float(hi)

        roc_lo, roc_hi = _ci(roc_rep)
        pr_lo, pr_hi = _ci(pr_rep)
        p5_lo, p5_hi = _ci(p5_rep)
        lift_lo, lift_hi = _ci(lift_rep)

        rows.append(
            {
                "repo": repo_name,
                "model": m_name,
                "roc_auc": pooled_m["roc_auc"],
                "roc_auc_ci_low": roc_lo,
                "roc_auc_ci_high": roc_hi,
                "pr_auc": pooled_m["pr_auc"],
                "pr_auc_ci_low": pr_lo,
                "pr_auc_ci_high": pr_hi,
                "precision_at_5": float(np.nanmean(p5_arr)) if len(p5_arr) else float("nan"),
                "precision_at_5_ci_low": p5_lo,
                "precision_at_5_ci_high": p5_hi,
                "lift_at_10": float(np.nanmean(lift_arr)) if len(lift_arr) else float("nan"),
                "lift_at_10_ci_low": lift_lo,
                "lift_at_10_ci_high": lift_hi,
                **meta_fields,
            }
        )

    return pd.DataFrame(rows), cutoff_auc_rows, boot_replicates


def _compute_strict_macro_with_cis(
    combined_ok: pd.DataFrame,
    repo_replicates: dict[str, dict[str, dict[str, np.ndarray]]],
    ok_repos: Sequence[str],
    models: Sequence[str],
) -> pd.DataFrame:
    """Compute macro means across ok_repos along with 95% CIs from aligned bootstrap draws."""
    macro_rows: list[dict[str, Any]] = []
    for m_name in models:
        sub = combined_ok[combined_ok["model"] == m_name] if not combined_ok.empty else pd.DataFrame()
        row: dict[str, Any] = {"model": m_name}
        for metric_key, out_col in (
            ("roc_auc", "macro_roc_auc"),
            ("pr_auc", "macro_pr_auc"),
            ("precision_at_5", "macro_P@5"),
            ("lift_at_10", "macro_lift@10%"),
        ):
            mean_val = float(sub[metric_key].mean()) if not sub.empty else float("nan")
            row[out_col] = mean_val
            if ok_repos and all(r in repo_replicates for r in ok_repos):
                stacked = np.vstack([repo_replicates[r][m_name][metric_key] for r in ok_repos])
                draw_means = np.nanmean(stacked, axis=0)
                fin = draw_means[np.isfinite(draw_means)]
                if len(fin) > 0:
                    lo, hi = np.percentile(fin, [2.5, 97.5])
                    row[f"{out_col}_ci_low"] = float(lo)
                    row[f"{out_col}_ci_high"] = float(hi)
                else:
                    row[f"{out_col}_ci_low"] = float("nan")
                    row[f"{out_col}_ci_high"] = float("nan")
            else:
                row[f"{out_col}_ci_low"] = float("nan")
                row[f"{out_col}_ci_high"] = float("nan")
        macro_rows.append(row)
    return pd.DataFrame(macro_rows)


def _compute_strict_paired(aucs_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run 2000-resample paired per-cutoff ROC-AUC bootstrap comparisons for strict A/B tests."""
    paired_list: list[dict[str, Any]] = []
    for label_p, m_a, m_b in STRICT_RETEST_PAIRS:
        if aucs_df.empty:
            paired_list.append(
                {
                    "label": label_p,
                    "name": label_p,
                    "model_a": m_a,
                    "model_b": m_b,
                    "mean_diff": float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "excludes_zero": False,
                    "direction": "not significant",
                    "n_cutoffs": 0,
                }
            )
            continue
        sa = aucs_df[aucs_df["model"] == m_a]
        sb = aucs_df[aucs_df["model"] == m_b]
        map_a = dict(zip(sa["repo_cutoff"], sa["roc_auc"]))
        map_b = dict(zip(sb["repo_cutoff"], sb["roc_auc"]))
        diff = paired_bootstrap_diff(map_a, map_b, n_boot=2000, seed=0)
        paired_list.append(
            {
                "label": label_p,
                "name": label_p,
                "model_a": m_a,
                "model_b": m_b,
                **diff,
                "direction": direction_label(diff.get("ci_low"), diff.get("ci_high")),
            }
        )
    return paired_list


def run_strict_retest(
    df: pd.DataFrame,
    window_days: int = 90,
    min_test_positives: int = MIN_TEST_POSITIVES,
    min_valid_cutoffs: int = MIN_TEST_CUTOFFS,
    max_test_fraction: float = MAX_TEST_FRACTION,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 10B per-repo strict-label experiments A (strict->strict) and B (broad->strict)."""
    for col in ("label", "label_strict"):
        if col not in df.columns:
            raise KeyError(f"Column {col!r} missing from dataset; rebuild with Phase 10B labeling first.")

    repo_list = sorted(df["repo"].astype(str).unique())
    conditions = (
        ("A_strict_to_strict", "label_strict", "label_strict"),
        ("B_broad_to_strict", "label", "label_strict"),
    )

    out_conditions: dict[str, dict[str, Any]] = {}
    status_rows: list[dict[str, Any]] = []
    splits_cache: dict[str, tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]] = {}

    for repo_name in repo_list:
        repo_df = df[df["repo"] == repo_name].copy()
        unique_cutoffs = sorted(repo_df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
        plan = _select_strict_holdout_cutoffs(
            repo_df,
            unique_cutoffs,
            min_test_positives=min_test_positives,
            min_valid_cutoffs=min_valid_cutoffs,
            max_test_fraction=max_test_fraction,
            test_label_col="label_strict",
        )
        test_cuts = plan["test_cutoffs_list"]
        first_dt = pd.Timestamp(test_cuts[0])
        purge_limit = first_dt - pd.Timedelta(days=window_days)
        n_test = int(plan["test_cutoffs"])
        train_cuts = [c for c in unique_cutoffs[:-n_test] if pd.Timestamp(c) <= purge_limit]
        train_own = repo_df[repo_df["cutoff"].astype(str).isin(train_cuts)].copy()
        test_own = repo_df[repo_df["cutoff"].astype(str).isin(test_cuts)].copy()
        test_own["label"] = test_own["label_strict"].astype(int)
        splits_cache[repo_name] = (plan, train_own, test_own)
        status_rows.append(
            {
                "repo": repo_name,
                "cutoffs": plan["total_cutoffs"],
                "test_cutoffs": plan["test_cutoffs"],
                "valid_cutoffs": plan["valid_cutoffs"],
                "test_positives": plan["test_positives"],
                "status": plan["status"],
            }
        )

    status_df = pd.DataFrame(status_rows)
    ok_repos = [r for r in repo_list if splits_cache[r][0]["status"] == "ok"]

    for cond_key, train_col, test_col in conditions:
        per_repo_tables: dict[str, pd.DataFrame] = {}
        ok_summary_frames: list[pd.DataFrame] = []
        ok_cutoff_aucs: list[dict[str, Any]] = []
        repo_replicates: dict[str, dict[str, dict[str, np.ndarray]]] = {}

        for idx, repo_name in enumerate(repo_list, start=1):
            plan, train_base, test_df = splits_cache[repo_name]
            if plan["status"] != "ok":
                continue
            train_df = train_base.copy()
            train_df["label"] = train_df[train_col].astype(int)
            scores = _score_strict_per_repo_models(
                train_df, test_df, seed=seed + idx, models=STRICT_RETEST_MODELS
            )
            repo_tbl, cutoff_auc_rows, reps = _summarize_strict_repo_predictions(
                test_df=test_df,
                scores=scores,
                models=STRICT_RETEST_MODELS,
                repo_name=repo_name,
                meta_fields={
                    "test_cutoffs": plan["test_cutoffs"],
                    "valid_cutoffs": plan["valid_cutoffs"],
                    "test_positives": plan["test_positives"],
                    "status": plan["status"],
                },
                n_bootstraps=n_bootstraps,
                seed=seed + idx * 100,
            )
            per_repo_tables[repo_name] = repo_tbl
            ok_summary_frames.append(repo_tbl)
            ok_cutoff_aucs.extend(cutoff_auc_rows)
            repo_replicates[repo_name] = reps

        combined_ok = pd.concat(ok_summary_frames, ignore_index=True) if ok_summary_frames else pd.DataFrame()
        macro_df = _compute_strict_macro_with_cis(
            combined_ok, repo_replicates, ok_repos, STRICT_RETEST_MODELS
        )
        paired_list = _compute_strict_paired(pd.DataFrame(ok_cutoff_aucs))

        out_conditions[cond_key] = {
            "train_col": train_col,
            "test_col": test_col,
            "per_repo_tables": per_repo_tables,
            "macro_summary": macro_df,
            "paired": paired_list,
        }

    return {"status_table": status_df, "ok_repos": ok_repos, "conditions": out_conditions}


def _format_strict_repo_table(df_tbl: pd.DataFrame) -> str:
    """Format per-repo strict re-test table with 95% CIs."""
    rows = []
    for _, r in df_tbl.iterrows():
        rows.append(
            {
                "model": str(r["model"]),
                "ROC-AUC": _fmt_val_ci(r["roc_auc"], r["roc_auc_ci_low"], r["roc_auc_ci_high"]),
                "PR-AUC": _fmt_val_ci(r["pr_auc"], r["pr_auc_ci_low"], r["pr_auc_ci_high"]),
                "P@5": _fmt_val_ci(r["precision_at_5"], r["precision_at_5_ci_low"], r["precision_at_5_ci_high"]),
                "lift@10%": _fmt_val_ci(r["lift_at_10"], r["lift_at_10_ci_low"], r["lift_at_10_ci_high"]),
                "test_cutoffs": int(r["test_cutoffs"]),
                "valid_cutoffs": int(r["valid_cutoffs"]),
                "test_positives": int(r["test_positives"]),
                "status": str(r["status"]),
            }
        )
    return pd.DataFrame(rows).to_string(index=False)


def _write_strict_retest_report(report_path: Path, dataset_csv: Path, res: dict[str, Any]) -> str:
    """Format and save the Phase 10B strict-label re-test report."""
    lines = [
        "# CodeRisk AI Phase 10B — Strict Issue-Linked Label Re-Test",
        "",
        f"- **Dataset:** `{dataset_csv}`",
        f"- **OK repos (`valid_cutoffs >= 8` and `strict_positives >= 30`):** {', '.join(res['ok_repos']) if res['ok_repos'] else 'none'}",
        "",
        "## Repository Sufficiency Under Strict Labels (`label_strict`)",
        "",
        "```text",
        res["status_table"].to_string(index=False),
        "```",
    ]
    titles = {
        "A_strict_to_strict": "Condition A: Train on `label_strict`, Test on `label_strict`",
        "B_broad_to_strict": "Condition B: Train on broad `label`, Test on `label_strict`",
    }
    for cond_key in ("A_strict_to_strict", "B_broad_to_strict"):
        cond = res["conditions"][cond_key]
        lines.extend(
            [
                "",
                f"## {titles[cond_key]}",
                "",
                f"### Macro Average (`status=ok`, n={len(res['ok_repos'])})",
                "",
                "```text",
                cond["macro_summary"].to_string(index=False, float_format=lambda v: f"{v:.3f}"),
                "```",
                "",
                "### Paired Per-Cutoff ROC-AUC Comparisons (2000 bootstraps)",
                "",
            ]
        )
        for item in cond["paired"]:
            n_cut = int(item["n_cutoffs"])
            if n_cut < MIN_TEST_CUTOFFS or not np.isfinite(item["mean_diff"]):
                lines.append(f"- `{item['label']}: insufficient (n={n_cut}) | direction: not significant | excludes 0? no`")
            else:
                direction = item.get("direction") or direction_label(item.get("ci_low"), item.get("ci_high"))
                ans = "yes" if item["excludes_zero"] else "no"
                lines.append(
                    f"- `{item['label']}: mean diff {item['mean_diff']:+.3f}, "
                    f"95% CI [{item['ci_low']:+.3f}, {item['ci_high']:+.3f}] -> {direction} | excludes 0? {ans} (n={n_cut})`"
                )
        for repo_name in res["ok_repos"]:
            lines.extend(
                [
                    "",
                    f"### Held-Out Repo: `{repo_name}`",
                    "",
                    "```text",
                    _format_strict_repo_table(cond["per_repo_tables"][repo_name]),
                    "```",
                ]
            )
    text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")

    repos_payload = [
        {
            "name": str(r["repo"]),
            "cutoffs": int(r["cutoffs"]),
            "test_cutoffs": int(r["test_cutoffs"]),
            "valid_cutoffs": int(r["valid_cutoffs"]),
            "positives": int(r["test_positives"]),
            "status": str(r["status"]),
        }
        for _, r in res["status_table"].iterrows()
    ]
    metrics_payload = {
        cond_key: {
            "macro": {
                str(r["model"]): dict(r)
                for _, r in cond["macro_summary"].iterrows()
            }
        }
        for cond_key, cond in res["conditions"].items()
    }
    comp_rows: list[dict[str, Any]] = []
    for cond_key, cond in res["conditions"].items():
        for item in cond["paired"]:
            n_cut = int(item["n_cutoffs"])
            is_ok = n_cut >= MIN_TEST_CUTOFFS and np.isfinite(item["mean_diff"])
            comp_rows.append(
                {
                    "name": f"{cond_key}: {item['label']}",
                    "condition": cond_key,
                    "model_a": item["model_a"],
                    "model_b": item["model_b"],
                    "mean_diff": item["mean_diff"],
                    "ci_low": item["ci_low"],
                    "ci_high": item["ci_high"],
                    "excludes_zero": bool(item["excludes_zero"]) if is_ok else False,
                    "direction": (
                        item.get("direction") or direction_label(item.get("ci_low"), item.get("ci_high"))
                    )
                    if is_ok
                    else "not significant",
                    "n_cutoffs": n_cut,
                }
            )
    json_payload = build_standard_report_payload(
        report_name="strict",
        git_commit=_get_git_commit_hash(Path.cwd()),
        repos=repos_payload,
        metrics=metrics_payload,
        comparisons=comp_rows,
        sanity={"null_check": {}, "split_integrity": {}},
        extra={"ok_repos": list(res["ok_repos"])},
    )
    write_standard_report_json(resolve_results_json_path(report_path, "strict"), json_payload)
    return text


def run_strict_walkforward(
    df: pd.DataFrame,
    min_train_cutoffs: int = 8,
    window_days: int = 90,
    min_strict_positives: int = MIN_TEST_POSITIVES,
    min_valid_cutoffs: int = MIN_TEST_CUTOFFS,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exploratory per-repo walk-forward evaluation on label_strict for conditions A and B."""
    for col in ("repo", "label", "label_strict"):
        if col not in df.columns:
            raise KeyError(f"Column {col!r} missing from dataset.")

    repo_list = sorted(df["repo"].astype(str).unique())
    status_rows: list[dict[str, Any]] = []
    repo_wf_cutoffs: dict[str, list[str]] = {}
    repo_frames: dict[str, pd.DataFrame] = {}

    for repo_name in repo_list:
        repo_df = df[df["repo"] == repo_name].copy()
        unique_cutoffs = sorted(repo_df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
        strict_cutoffs = [
            c for c in unique_cutoffs if int(repo_df.loc[repo_df["cutoff"].astype(str) == c, "label_strict"].sum()) >= 1
        ]
        first_strict = strict_cutoffs[0] if strict_cutoffs else "none"
        last_strict = strict_cutoffs[-1] if strict_cutoffs else "none"

        # Walk-forward test cutoffs: all cutoffs after min_train_cutoffs that have >=1 purged train cutoff.
        eligible_wf_cutoffs: list[str] = []
        for idx in range(min_train_cutoffs, len(unique_cutoffs)):
            test_cutoff = unique_cutoffs[idx]
            purge_limit = pd.Timestamp(test_cutoff) - pd.Timedelta(days=window_days)
            train_cuts = [c for c in unique_cutoffs[:idx] if pd.Timestamp(c) <= purge_limit]
            if train_cuts:
                eligible_wf_cutoffs.append(test_cutoff)

        wf_test_df = repo_df[repo_df["cutoff"].astype(str).isin(eligible_wf_cutoffs)]
        test_cutoffs_n = len(eligible_wf_cutoffs)
        valid_cutoffs_n = count_valid_cutoffs(wf_test_df, eligible_wf_cutoffs, label_col="label_strict")
        strict_pos_n = int(wf_test_df["label_strict"].sum()) if not wf_test_df.empty else 0
        status = (
            "ok"
            if (strict_pos_n >= min_strict_positives and valid_cutoffs_n >= min_valid_cutoffs)
            else "insufficient"
        )
        status_rows.append(
            {
                "repo": repo_name,
                "first_strict_cutoff": first_strict,
                "last_strict_cutoff": last_strict,
                "test_cutoffs": test_cutoffs_n,
                "valid_cutoffs": valid_cutoffs_n,
                "strict_positives": strict_pos_n,
                "status": status,
            }
        )
        repo_wf_cutoffs[repo_name] = eligible_wf_cutoffs
        repo_frames[repo_name] = repo_df

    status_df = pd.DataFrame(status_rows)
    ok_repos = [r["repo"] for r in status_rows if r["status"] == "ok"]
    conditions = (
        ("A_strict_to_strict", "label_strict", "label_strict"),
        ("B_broad_to_strict", "label", "label_strict"),
    )
    out_conditions: dict[str, dict[str, Any]] = {}

    for cond_key, train_col, test_col in conditions:
        per_repo_tables: dict[str, pd.DataFrame] = {}
        ok_summary_frames: list[pd.DataFrame] = []
        ok_cutoff_aucs: list[dict[str, Any]] = []
        repo_replicates: dict[str, dict[str, dict[str, np.ndarray]]] = {}

        for r_idx, repo_name in enumerate(ok_repos, start=1):
            repo_df = repo_frames[repo_name]
            unique_cutoffs = sorted(repo_df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
            wf_set = set(repo_wf_cutoffs[repo_name])

            fold_test_parts: list[pd.DataFrame] = []
            fold_scores: dict[str, list[np.ndarray]] = {m: [] for m in STRICT_WALKFORWARD_MODELS}

            for idx in range(min_train_cutoffs, len(unique_cutoffs)):
                test_cutoff = unique_cutoffs[idx]
                if test_cutoff not in wf_set:
                    continue
                test_dt = pd.Timestamp(test_cutoff)
                purge_limit = test_dt - pd.Timedelta(days=window_days)
                train_cutoffs = [c for c in unique_cutoffs[:idx] if pd.Timestamp(c) <= purge_limit]
                assert test_cutoff not in train_cutoffs, f"Test cutoff {test_cutoff} leaked into train"

                train_df = repo_df[repo_df["cutoff"].astype(str).isin(train_cutoffs)].copy()
                train_df["label"] = train_df[train_col].astype(int)
                test_df = repo_df[repo_df["cutoff"].astype(str) == test_cutoff].copy()
                test_df["label"] = test_df[test_col].astype(int)

                assert pd.to_datetime(train_df["cutoff"]).max() < test_dt

                f_scores = _score_strict_per_repo_models(
                    train_df=train_df,
                    test_df=test_df,
                    seed=seed + idx + r_idx * 1000,
                    models=STRICT_WALKFORWARD_MODELS,
                )
                fold_test_parts.append(test_df)
                for m_name in STRICT_WALKFORWARD_MODELS:
                    fold_scores[m_name].append(f_scores[m_name])

            pooled_test_df = pd.concat(fold_test_parts, ignore_index=True)
            pooled_scores = {m_name: np.concatenate(fold_scores[m_name]) for m_name in STRICT_WALKFORWARD_MODELS}
            supp_row = next(r for r in status_rows if r["repo"] == repo_name)
            repo_tbl, cutoff_auc_rows, reps = _summarize_strict_repo_predictions(
                test_df=pooled_test_df,
                scores=pooled_scores,
                models=STRICT_WALKFORWARD_MODELS,
                repo_name=repo_name,
                meta_fields={
                    "test_cutoffs": supp_row["test_cutoffs"],
                    "valid_cutoffs": supp_row["valid_cutoffs"],
                    "test_positives": supp_row["strict_positives"],
                    "status": supp_row["status"],
                },
                n_bootstraps=n_bootstraps,
                seed=seed + r_idx * 100,
            )
            per_repo_tables[repo_name] = repo_tbl
            ok_summary_frames.append(repo_tbl)
            ok_cutoff_aucs.extend(cutoff_auc_rows)
            repo_replicates[repo_name] = reps

        combined_ok = pd.concat(ok_summary_frames, ignore_index=True) if ok_summary_frames else pd.DataFrame()
        macro_df = _compute_strict_macro_with_cis(
            combined_ok, repo_replicates, ok_repos, STRICT_WALKFORWARD_MODELS
        )
        paired_list = _compute_strict_paired(pd.DataFrame(ok_cutoff_aucs))
        out_conditions[cond_key] = {
            "train_col": train_col,
            "test_col": test_col,
            "per_repo_tables": per_repo_tables,
            "macro_summary": macro_df,
            "paired": paired_list,
        }

    return {"status_table": status_df, "ok_repos": ok_repos, "conditions": out_conditions}


def _format_strict_macro_table(macro_df: pd.DataFrame) -> str:
    """Format strict macro table including 95% bootstrap intervals."""
    rows: list[dict[str, Any]] = []
    for _, r in macro_df.iterrows():
        rows.append(
            {
                "model": str(r["model"]),
                "ROC-AUC": _fmt_val_ci(r["macro_roc_auc"], r["macro_roc_auc_ci_low"], r["macro_roc_auc_ci_high"]),
                "PR-AUC": _fmt_val_ci(r["macro_pr_auc"], r["macro_pr_auc_ci_low"], r["macro_pr_auc_ci_high"]),
                "P@5": _fmt_val_ci(r["macro_P@5"], r["macro_P@5_ci_low"], r["macro_P@5_ci_high"]),
                "lift@10%": _fmt_val_ci(r["macro_lift@10%"], r["macro_lift@10%_ci_low"], r["macro_lift@10%_ci_high"]),
            }
        )
    return pd.DataFrame(rows).to_string(index=False)


def _write_strict_walkforward_report(report_path: Path, dataset_csv: Path, res: dict[str, Any]) -> str:
    """Format and write the exploratory Phase 10B-2 walk-forward strict-label report."""
    lines = [
        "# CodeRisk AI Phase 10B-2 — Exploratory Strict-Label Walk-Forward Evaluation",
        "",
        f"- **Dataset:** `{dataset_csv}`",
        f"- **Gate:** `strict_positives >= 30` and `valid_cutoffs >= 8` (per-repo walk-forward)",
        f"- **OK repos ({len(res['ok_repos'])}):** {', '.join(res['ok_repos']) if res['ok_repos'] else 'none'}",
        "",
        "## Repository Walk-Forward Sufficiency (`label_strict`)",
        "",
        "```text",
        res["status_table"].to_string(index=False),
        "```",
    ]
    titles = {
        "A_strict_to_strict": "Condition A: Train on `label_strict`, Test on `label_strict`",
        "B_broad_to_strict": "Condition B: Train on broad `label`, Test on `label_strict`",
    }
    for cond_key in ("A_strict_to_strict", "B_broad_to_strict"):
        cond = res["conditions"][cond_key]
        lines.extend(
            [
                "",
                f"## {titles[cond_key]}",
                "",
                f"### Macro Average (`status=ok`, n={len(res['ok_repos'])}; 95% cutoff-cluster bootstrap CI)",
                "",
                "```text",
                _format_strict_macro_table(cond["macro_summary"]),
                "```",
                "",
                "### Paired Per-Cutoff ROC-AUC Comparisons (2000 bootstraps, seed 0)",
                "",
            ]
        )
        for item in cond["paired"]:
            n_cut = int(item["n_cutoffs"])
            if n_cut < MIN_TEST_CUTOFFS or not np.isfinite(item["mean_diff"]):
                lines.append(f"- `{item['label']}: insufficient (n={n_cut}) | direction: not significant | excludes 0? no`")
            else:
                direction = item.get("direction") or direction_label(item.get("ci_low"), item.get("ci_high"))
                ans = "yes" if item["excludes_zero"] else "no"
                lines.append(
                    f"- `{item['label']}: mean diff {item['mean_diff']:+.3f}, "
                    f"95% CI [{item['ci_low']:+.3f}, {item['ci_high']:+.3f}] -> {direction} | excludes 0? {ans} (n={n_cut})`"
                )
        for repo_name in res["ok_repos"]:
            lines.extend(
                [
                    "",
                    f"### Walk-Forward Repo: `{repo_name}`",
                    "",
                    "```text",
                    _format_strict_repo_table(cond["per_repo_tables"][repo_name]),
                    "```",
                ]
            )
    text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")

    repos_payload = [
        {
            "name": str(r["repo"]),
            "cutoffs": int(r["test_cutoffs"]),
            "test_cutoffs": int(r["test_cutoffs"]),
            "valid_cutoffs": int(r["valid_cutoffs"]),
            "positives": int(r["strict_positives"]),
            "status": str(r["status"]),
        }
        for _, r in res["status_table"].iterrows()
    ]
    metrics_payload = {
        cond_key: {
            "macro": {
                str(r["model"]): dict(r)
                for _, r in cond["macro_summary"].iterrows()
            }
        }
        for cond_key, cond in res["conditions"].items()
    }
    comp_rows: list[dict[str, Any]] = []
    for cond_key, cond in res["conditions"].items():
        for item in cond["paired"]:
            n_cut = int(item["n_cutoffs"])
            is_ok = n_cut >= MIN_TEST_CUTOFFS and np.isfinite(item["mean_diff"])
            comp_rows.append(
                {
                    "name": f"{cond_key}: {item['label']}",
                    "condition": cond_key,
                    "model_a": item["model_a"],
                    "model_b": item["model_b"],
                    "mean_diff": item["mean_diff"],
                    "ci_low": item["ci_low"],
                    "ci_high": item["ci_high"],
                    "excludes_zero": bool(item["excludes_zero"]) if is_ok else False,
                    "direction": (
                        item.get("direction") or direction_label(item.get("ci_low"), item.get("ci_high"))
                    )
                    if is_ok
                    else "not significant",
                    "n_cutoffs": n_cut,
                }
            )
    json_payload = build_standard_report_payload(
        report_name="strict_walkforward",
        git_commit=_get_git_commit_hash(Path.cwd()),
        repos=repos_payload,
        metrics=metrics_payload,
        comparisons=comp_rows,
        sanity={"null_check": {}, "split_integrity": {}},
        extra={"ok_repos": list(res["ok_repos"])},
    )
    write_standard_report_json(resolve_results_json_path(report_path, "strict_walkforward"), json_payload)
    return text


def build_strict_walkforward_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `python -m backend.ml.pooled strict-walkforward`."""
    parser = argparse.ArgumentParser(description="Run Phase 10B-2 exploratory strict walk-forward evaluation.")
    parser.add_argument("subcommand", choices=("strict-walkforward",))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/features/pooled_dataset.csv"),
        help="Path to pooled_dataset.csv",
    )
    parser.add_argument("--report", type=Path, default=Path("docs/results_strict_walkforward.md"))
    parser.add_argument("--min-train-cutoffs", type=int, default=8)
    parser.add_argument("--window", type=int, default=90)
    parser.add_argument("--n-bootstraps", type=int, default=1000)
    parser.add_argument("--keep-generated", action="store_true")
    return parser


def build_strict_retest_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `python -m backend.ml.pooled strict-retest`."""
    parser = argparse.ArgumentParser(description="Run Phase 10B strict-label A/B re-test.")
    parser.add_argument("subcommand", choices=("strict-retest",))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/features/pooled_dataset.csv"),
        help="Path to pooled_dataset.csv",
    )
    parser.add_argument("--report", type=Path, default=Path("docs/results_strict.md"))
    parser.add_argument("--n-bootstraps", type=int, default=1000)
    parser.add_argument("--keep-generated", action="store_true")
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for leave-one-repo-out pooled evaluation and training."""
    parser = argparse.ArgumentParser(
        description="Leave-one-repo-out evaluation and pooled model training."
    )
    parser.add_argument(
        "dataset_csv",
        type=Path,
        default=Path("data/features/pooled_dataset.csv"),
        nargs="?",
        help="Path to pooled_dataset.csv (default: data/features/pooled_dataset.csv).",
    )
    parser.add_argument("--window", type=int, default=90, help="Label window days (default: 90).")
    parser.add_argument(
        "--min-test-positives",
        type=int,
        default=MIN_TEST_POSITIVES,
        help="Target minimum positives for auto test cutoffs per repo (default: 30).",
    )
    parser.add_argument(
        "--n-bootstraps",
        type=int,
        default=1000,
        help="Number of cutoff-cluster bootstraps per repo CI (default: 1000).",
    )
    parser.add_argument("--label-col", default="label", help="Training/eval label column (default: label).")
    parser.add_argument("--test-label-col", default=None, help="Optional separate test label column.")
    parser.add_argument("--sanity-repo", default="requests", help="Repo for LORO sanity checks.")
    parser.add_argument("--sanity", action="store_true", help="Run 30-seed LORO sanity checks.")
    parser.add_argument("--report", type=Path, default=None, help="Output markdown report path.")
    parser.add_argument("--save", action="store_true", help="Train and save final pooled model.")
    parser.add_argument("--model-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--name", default="pooled")
    parser.add_argument("--keep-generated", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run LORO pooled evaluation, sanity checks, report export, and model save."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "diagnose-holdout":
        return _run_diagnose_cli(raw_argv)
    if raw_argv and raw_argv[0] == "strict-retest":
        s_args = build_strict_retest_parser().parse_args(raw_argv)
        if not s_args.dataset.is_file():
            raise FileNotFoundError(f"Dataset CSV does not exist: {s_args.dataset}")
        df_s = pd.read_csv(s_args.dataset)
        if not s_args.keep_generated:
            df_s = drop_generated(df_s)
        res_s = run_strict_retest(df_s, n_bootstraps=s_args.n_bootstraps)
        text_s = _write_strict_retest_report(s_args.report, s_args.dataset, res_s)
        print(text_s)
        return 0
    if raw_argv and raw_argv[0] == "strict-walkforward":
        wf_args = build_strict_walkforward_parser().parse_args(raw_argv)
        if not wf_args.dataset.is_file():
            raise FileNotFoundError(f"Dataset CSV does not exist: {wf_args.dataset}")
        df_wf = pd.read_csv(wf_args.dataset)
        if not wf_args.keep_generated:
            df_wf = drop_generated(df_wf)
        res_wf = run_strict_walkforward(
            df_wf,
            min_train_cutoffs=wf_args.min_train_cutoffs,
            window_days=wf_args.window,
            n_bootstraps=wf_args.n_bootstraps,
        )
        text_wf = _write_strict_walkforward_report(wf_args.report, wf_args.dataset, res_wf)
        print(text_wf)
        return 0

    args = build_parser().parse_args(raw_argv)
    if not args.dataset_csv.is_file():
        raise FileNotFoundError(f"Dataset CSV does not exist: {args.dataset_csv}")

    df = pd.read_csv(args.dataset_csv)
    if not args.keep_generated:
        print(format_dropped_generated_summary(df))
        df = drop_generated(df)

    train_label_col = str(args.label_col)
    test_label_col = str(args.test_label_col or args.label_col)

    results = evaluate_leave_one_repo_out(
        df,
        window_days=args.window,
        min_test_positives=args.min_test_positives,
        n_bootstraps=args.n_bootstraps,
        label_col=train_label_col,
        test_label_col=test_label_col,
    )
    print("\nHeld-out repo sufficiency summary:")
    print(format_repo_status_table(results["repo_status_table"]))

    print(f"\nMacro-average across held-out repos (status=ok only, n={len(results['ok_repos'])}):")
    print(format_macro_table(results["macro_summary"]))

    print(f"\nMacro-average across all held-out repos (including insufficient, n={len(results['repos'])}):")
    print(format_macro_table(results["macro_summary_all"]))

    print(f"\nOverall paired per-cutoff ROC-AUC comparisons — status=ok only (2000 bootstraps, n={len(results['ok_repos'])} repos):")
    for item in results["overall_paired"]:
        print(f"  {_format_paired_line(item)}")

    print(f"\nOverall paired per-cutoff ROC-AUC comparisons — all repos including insufficient (2000 bootstraps, n={len(results['repos'])} repos):")
    for item in results["overall_paired_all"]:
        print(f"  {_format_paired_line(item)}")

    sanity_lines: list[str] = []
    sanity_data: dict[str, Any] = {"null_check": {}, "split_integrity": {}}
    if args.sanity:
        logger.info("Running 30-seed pooled sanity checks on held-out %s...", args.sanity_repo)
        sanity_lines, sanity_data = run_pooled_sanity_checks_with_data(
            df,
            sanity_repo=args.sanity_repo,
            window_days=args.window,
            min_test_positives=args.min_test_positives,
        )
        print("\nSanity checks:")
        for line in sanity_lines:
            print(f"  {line}")

    chosen_features, feature_decision = select_pooled_final_features(
        results["macro_summary"],
        results["overall_paired"],
    )
    print(f"\n{feature_decision}")

    if args.save:
        model_path, meta_path = save_pooled_model(
            df=df,
            feature_names=chosen_features,
            results=results,
            model_dir=args.model_dir,
            name=args.name,
            label_col=train_label_col,
        )
        print(f"Saved pooled model to {model_path} and metadata to {meta_path}")

    if args.report is not None:
        out_path = write_pooled_report(
            report_path=args.report,
            dataset_csv=args.dataset_csv,
            df=df,
            results=results,
            sanity_lines=sanity_lines or None,
            feature_decision=feature_decision,
            sanity_data=sanity_data if args.sanity else None,
        )
        print(f"Wrote pooled evaluation report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
