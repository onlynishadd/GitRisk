from __future__ import annotations

import argparse
from collections.abc import Mapping
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from backend.pipeline.features import is_generated_data

logger = logging.getLogger(__name__)


def _generated_row_mask(df: pd.DataFrame) -> pd.Series:
    """Return boolean Series marking rows identified as generated data files."""
    if df.empty:
        return pd.Series(dtype=bool, index=df.index)
    flags = [
        is_generated_data(
            str(fp),
            int(0 if pd.isna(nloc) else nloc),
            int(0 if pd.isna(n_fn) else n_fn),
        )
        for fp, nloc, n_fn in zip(df["file_path"], df["nloc"], df["n_functions"])
    ]
    return pd.Series(flags, index=df.index, dtype=bool)


def drop_generated(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with generated data-table rows removed."""
    if df.empty:
        return df.copy()
    mask = _generated_row_mask(df)
    return df.loc[~mask].reset_index(drop=True)


def format_dropped_generated_summary(raw_df: pd.DataFrame) -> str:
    """Summarize dropped generated rows, distinct files, and nloc share at last cutoff."""
    if raw_df.empty:
        return "Dropped 0 generated rows across 0 distinct files (0.0% of nloc)."

    mask = _generated_row_mask(raw_df)
    n_rows = int(mask.sum())
    n_files = int(raw_df.loc[mask, "file_path"].nunique())

    if "cutoff" in raw_df.columns:
        last_cutoff = sorted(
            raw_df["cutoff"].astype(str).unique(),
            key=lambda c: pd.Timestamp(c),
        )[-1]
        scope_df = raw_df[raw_df["cutoff"].astype(str) == last_cutoff]
        scope_mask = mask.loc[scope_df.index]
        scope_label = f"at last cutoff {last_cutoff}"
    else:
        scope_df = raw_df
        scope_mask = mask
        scope_label = "overall"

    total_nloc = float(scope_df["nloc"].fillna(0).sum())
    dropped_nloc = float(scope_df.loc[scope_mask, "nloc"].fillna(0).sum())
    share_pct = (dropped_nloc / total_nloc * 100.0) if total_nloc > 0 else 0.0
    return (
        f"Dropped {n_rows} generated rows across {n_files} distinct files "
        f"({share_pct:.1f}% of nloc {scope_label})."
    )


def _validate_inputs(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    frac: float = 0.10,
    k: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate label/score arrays and compute the top-k cutoff count."""
    y_arr = np.asarray(y_true, dtype=float)
    s_arr = np.asarray(scores, dtype=float)
    if y_arr.ndim != 1 or s_arr.ndim != 1 or len(y_arr) != len(s_arr):
        raise ValueError("y_true and scores must be 1D arrays of identical length")
    if len(y_arr) == 0:
        raise ValueError("y_true and scores must not be empty")

    if k is not None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        top_k = min(int(k), len(s_arr))
    else:
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"frac must be in (0, 1], got {frac}")
        top_k = min(len(s_arr), max(1, int(round(len(s_arr) * frac))))
    return y_arr, s_arr, top_k


def precision_at_k(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    frac: float = 0.10,
    k: int | None = None,
) -> float:
    """Return the fraction of positives in the top-k (or top frac) ranked rows."""
    y_arr, s_arr, top_k = _validate_inputs(y_true, scores, frac=frac, k=k)
    # Use mergesort for deterministic tie-breaking; map NaNs to -inf so they rank last.
    safe_scores = np.nan_to_num(s_arr, nan=-np.inf)
    top_idx = np.argsort(-safe_scores, kind="mergesort")[:top_k]
    return float(y_arr[top_idx].mean())


def recall_at_k(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    frac: float = 0.10,
    k: int | None = None,
) -> float:
    """Return the fraction of all positives captured in the top-k (or top frac) rows."""
    y_arr, s_arr, top_k = _validate_inputs(y_true, scores, frac=frac, k=k)
    total_positives = float(y_arr.sum())
    if total_positives <= 0.0:
        return float("nan")
    safe_scores = np.nan_to_num(s_arr, nan=-np.inf)
    top_idx = np.argsort(-safe_scores, kind="mergesort")[:top_k]
    return float(y_arr[top_idx].sum() / total_positives)


def lift_at_k(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    frac: float = 0.10,
    k: int | None = None,
) -> float:
    """Return precision_at_k divided by the overall positive base rate."""
    y_arr, s_arr, _ = _validate_inputs(y_true, scores, frac=frac, k=k)
    base_rate = float(y_arr.mean())
    if base_rate <= 0.0:
        return float("nan")
    return precision_at_k(y_arr, s_arr, frac=frac, k=k) / base_rate


def recall_at_effort(
    df: pd.DataFrame,
    score_col: str,
    frac: float = 0.2,
) -> float:
    """Return fraction of positives found while inspecting up to frac of total nloc."""
    if df.empty:
        raise ValueError("df must not be empty")
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"frac must be in (0, 1], got {frac}")

    ordered = df.sort_values(score_col, ascending=False, kind="mergesort").copy()
    nloc_vals = ordered["nloc"].fillna(0).astype(float)
    budget = frac * float(nloc_vals.sum())
    reviewed = ordered[nloc_vals.cumsum() <= budget]
    return float(reviewed["label"].sum() / max(int(ordered["label"].sum()), 1))


def evaluate_cutoff_ranking(df: pd.DataFrame, score_col: str) -> dict[str, float]:
    """Compute per-cutoff ranking metrics including P@3, P@5, and recall@20%LOC."""
    y_arr = df["label"].to_numpy(dtype=int)
    if y_arr.sum() <= 0:
        return {
            "precision_at_3": float("nan"),
            "precision_at_5": float("nan"),
            "precision_at_10": float("nan"),
            "recall_at_10": float("nan"),
            "lift_at_10": float("nan"),
            "recall_at_20_loc": float("nan"),
        }

    s_arr = df[score_col].to_numpy(dtype=float)
    return {
        "precision_at_3": precision_at_k(y_arr, s_arr, k=3),
        "precision_at_5": precision_at_k(y_arr, s_arr, k=5),
        "precision_at_10": precision_at_k(y_arr, s_arr, frac=0.10),
        "recall_at_10": recall_at_k(y_arr, s_arr, frac=0.10),
        "lift_at_10": lift_at_k(y_arr, s_arr, frac=0.10),
        "recall_at_20_loc": recall_at_effort(df, score_col, frac=0.20),
    }


def evaluate_scores(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    frac: float = 0.10,
    warn_single_class: bool = True,
) -> dict[str, float]:
    """Compute ranking and discrimination metrics (never accuracy)."""
    y_arr, s_arr, _ = _validate_inputs(y_true, scores, frac=frac)
    base_rate = float(y_arr.mean())

    if len(np.unique(y_arr)) < 2:
        if warn_single_class:
            logger.warning(
                "Only one class present in y_true (base_rate=%.3f); returning NaN metrics.",
                base_rate,
            )
        return {
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "precision_at_10": float("nan"),
            "recall_at_10": float("nan"),
            "lift_at_10": float("nan"),
            "base_rate": base_rate,
        }

    safe_scores = np.nan_to_num(s_arr, nan=0.0)
    return {
        "roc_auc": float(roc_auc_score(y_arr, safe_scores)),
        "pr_auc": float(average_precision_score(y_arr, safe_scores)),
        "precision_at_10": precision_at_k(y_arr, safe_scores, frac=frac),
        "recall_at_10": recall_at_k(y_arr, safe_scores, frac=frac),
        "lift_at_10": lift_at_k(y_arr, safe_scores, frac=frac),
        "base_rate": base_rate,
    }


def _to_paired_arrays(
    per_cutoff_a: Mapping[str, float] | pd.Series | Sequence[float] | np.ndarray,
    per_cutoff_b: Mapping[str, float] | pd.Series | Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align mapping/Series inputs by shared keys or convert sequence inputs to arrays."""
    if isinstance(per_cutoff_a, (Mapping, pd.Series)) and isinstance(
        per_cutoff_b, (Mapping, pd.Series)
    ):
        map_a = per_cutoff_a.to_dict() if isinstance(per_cutoff_a, pd.Series) else per_cutoff_a
        map_b = per_cutoff_b.to_dict() if isinstance(per_cutoff_b, pd.Series) else per_cutoff_b
        common_keys = sorted(set(map_a) & set(map_b))
        arr_a = np.asarray([float(map_a[k]) for k in common_keys], dtype=float)
        arr_b = np.asarray([float(map_b[k]) for k in common_keys], dtype=float)
        return arr_a, arr_b

    arr_a = np.asarray(per_cutoff_a, dtype=float)
    arr_b = np.asarray(per_cutoff_b, dtype=float)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError(
            f"per_cutoff_a and per_cutoff_b must be 1D with matching shape, "
            f"got {arr_a.shape} and {arr_b.shape}"
        )
    return arr_a, arr_b


def paired_bootstrap_diff(
    per_cutoff_a: Mapping[str, float] | pd.Series | Sequence[float] | np.ndarray,
    per_cutoff_b: Mapping[str, float] | pd.Series | Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap the paired mean cutoff difference (a - b) and check whether 95% CI excludes 0."""
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")

    arr_a, arr_b = _to_paired_arrays(per_cutoff_a, per_cutoff_b)
    valid = np.isfinite(arr_a) & np.isfinite(arr_b)
    diffs = arr_a[valid] - arr_b[valid]
    if len(diffs) == 0:
        return {
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "excludes_zero": False,
            "n_cutoffs": 0,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    excludes_zero = bool((ci_low > 0.0) or (ci_high < 0.0))
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "excludes_zero": excludes_zero,
        "n_cutoffs": int(len(diffs)),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for evaluating a predictions CSV."""
    parser = argparse.ArgumentParser(
        description="Evaluate defect risk predictions using ranking and AUC metrics."
    )
    parser.add_argument("predictions_csv", type=Path, help="CSV with labels and scores.")
    parser.add_argument(
        "--label-col",
        "--y-col",
        dest="y_col",
        default="label",
        help="Ground-truth column (default: label).",
    )
    parser.add_argument("--score-col", default="score", help="Score column (default: score).")
    parser.add_argument("--frac", type=float, default=0.10, help="Top fraction k (default: 0.10).")
    parser.add_argument(
        "--keep-generated",
        action="store_true",
        help="Keep generated lookup/data files instead of dropping them.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run evaluation from the command line on a CSV file."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)
    df = pd.read_csv(args.predictions_csv)
    if not args.keep_generated and {"file_path", "nloc", "n_functions"}.issubset(df.columns):
        print(format_dropped_generated_summary(df))
        df = drop_generated(df)
    metrics = evaluate_scores(df[args.y_col].to_numpy(), df[args.score_col].to_numpy(), frac=args.frac)
    for key, val in metrics.items():
        print(f"{key}: {val:.4f}" if np.isfinite(val) else f"{key}: nan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
