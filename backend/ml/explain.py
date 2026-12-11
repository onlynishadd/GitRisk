from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

import lizard
import matplotlib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from backend.ml.evaluate import drop_generated, format_dropped_generated_summary
from backend.pipeline.features import (
    FEATURE_SCHEMA_VERSION,
    _ensure_utc,
    _normalize_repo_path,
    _parse_cutoff_date,
    build_feature_table,
    build_feature_table_from_commits,
    snapshot_commit,
)
from backend.pipeline.ingest import run_git

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

MAX_CCN_FLAG: int = 10
MAX_NLOC_FLAG: int = 60
MAX_PARAMS_FLAG: int = 5
DEFAULT_LOOKBACK_DAYS: int = 180

HEURISTIC_EXTRA_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {"vendor", "third_party", "node_modules", "migrations"}
)
HEURISTIC_SIGNAL_COLUMNS: tuple[str, ...] = (
    "nloc",
    "max_ccn",
    "churn_last_90d",
    "n_commits",
    "prior_bugfixes",
)

SENTINEL_PHRASES: dict[str, str] = {
    "days_since_last_bugfix": "no bug fix in the lookback window",
    "days_since_last_change": "no changes in the lookback window",
}

FEATURE_PHRASES: dict[str, str] = {
    "n_commits": "{value:.0f} commits in the lookback window",
    "n_authors": "{value:.0f} different authors recently",
    "lines_added": "{value:.0f} lines added recently",
    "lines_deleted": "{value:.0f} lines deleted recently",
    "churn": "{value:.0f} lines changed recently",
    "avg_commit_size": "{value:.1f} lines changed per commit on average",
    "days_since_last_change": "last changed {value:.0f} days ago",
    "commits_last_30d": "{value:.0f} commits in the last 30 days",
    "churn_last_30d": "{value:.0f} lines changed in the last 30 days",
    "top_author_share": "{value:.0%} of recent commits were by one author",
    "n_authors_last_90d": "{value:.0f} different authors in the last 90 days",
    "churn_last_90d": "{value:.0f} lines changed in the last 90 days",
    "n_cochanged_files": "co-changed with {value:.0f} other files recently",
    "churn_per_nloc": "{value:.2f} churn lines per line of code",
    "recent_churn_share": "{value:.0%} of lookback churn happened in the last 30 days",
    "churn_trend": "recent 30-day vs 90-day churn ratio is {value:.2f}",
    "bugfix_commit_ratio": "{value:.0%} of recent commits were bug fixes",
    "file_age_days": "file is {value:.0f} days old",
    "prior_bugfixes": "{value:.0f} bug fixes in the lookback window",
    "bugfixes_last_90d": "{value:.0f} bug fixes in the last 90 days",
    "days_since_last_bugfix": "last bug fix was {value:.0f} days ago",
    "nloc": "{value:.0f} lines of code",
    "n_functions": "{value:.0f} functions in file",
    "has_functions": "file contains functions (indicator={value:.0f})",
    "avg_ccn": "average cyclomatic complexity is {value:.1f}",
    "max_ccn": "most complex function has cyclomatic complexity {value:.0f}",
    "sum_ccn": "total cyclomatic complexity is {value:.0f}",
    "max_params": "largest function takes {value:.0f} parameters",
    "max_function_nloc": "longest function is {value:.0f} lines",
    "avg_function_nloc": "average function length is {value:.1f} lines",
}


@dataclass(frozen=True)
class Reason:
    """Human-readable explanation for one feature's SHAP contribution."""

    feature: str
    value: float
    shap_value: float
    direction: str
    percentile: float
    text: str


@dataclass(frozen=True)
class FunctionRisk:
    """Complexity-based risk breakdown for one function inside a file."""

    name: str
    start_line: int
    end_line: int
    ccn: int
    nloc: int
    parameter_count: int
    flags: list[str]


def load_model(
    name: str,
    models_dir: Path = Path("data/models"),
) -> tuple[XGBClassifier, dict[str, Any]]:
    """Load a saved XGBoost model and its metadata JSON (including feature order)."""
    model_path = models_dir / f"{name}.json"
    meta_path = models_dir / f"{name}_meta.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model file not found: {model_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Model metadata file not found: {meta_path}")

    model = XGBClassifier()
    model.load_model(str(model_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if "features" not in meta or not meta["features"]:
        raise ValueError(f"Metadata file {meta_path} does not define 'features'")
    return model, meta


def compute_shap(model: XGBClassifier, X: pd.DataFrame) -> shap.Explanation:
    """Compute log-odds TreeSHAP values for feature matrix X."""
    explainer = shap.TreeExplainer(model)
    return explainer(X)


def _format_feature_phrase(
    feature: str,
    value: float,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> str:
    """Format a feature value into human text, replacing lookback-cap sentinels."""
    if feature in SENTINEL_PHRASES and abs(value - float(lookback_days)) < 1e-6:
        return SENTINEL_PHRASES[feature]
    template = FEATURE_PHRASES.get(feature, f"{feature} = {{value:.2f}}")
    return template.format(value=value)


def _is_constant_in_reference(
    feature: str,
    value: float,
    reference_df: pd.DataFrame,
) -> bool:
    """Return True when every non-NaN file in reference_df shares the same value."""
    if feature not in reference_df.columns or np.isnan(value):
        return False
    ref_vals = pd.to_numeric(reference_df[feature], errors="coerce").dropna().to_numpy(
        dtype=float
    )
    if len(ref_vals) == 0:
        return False
    return bool(np.all(ref_vals == value))


def _format_feature_reason(
    feature: str,
    value: float,
    shap_value: float,
    reference_df: pd.DataFrame,
) -> Reason:
    """Build a Reason dataclass comparing feature value against reference_df."""
    direction = "increases" if shap_value > 0 else "decreases"

    if np.isnan(value):
        phrase = f"{feature} is missing"
        percentile = 0.0
        comparison = "no value"
    else:
        phrase = _format_feature_phrase(feature, value)
        if feature in reference_df.columns:
            ref_vals = pd.to_numeric(reference_df[feature], errors="coerce").dropna().to_numpy(
                dtype=float
            )
        else:
            ref_vals = np.array([], dtype=float)

        if len(ref_vals) == 0:
            percentile = 0.0
            comparison = "no reference"
        else:
            percentile = float(np.mean(ref_vals < value) * 100.0)
            if percentile >= 50.0:
                comparison = f"higher than {percentile:.0f}% of files"
            else:
                higher_pct = float(np.mean(ref_vals > value) * 100.0)
                if higher_pct > 0.0:
                    comparison = f"lower than {higher_pct:.0f}% of files"
                else:
                    comparison = "tied with all files"

    return Reason(
        feature=feature,
        value=0.0 if np.isnan(value) else float(value),
        shap_value=float(shap_value),
        direction=direction,
        percentile=percentile,
        text=f"{phrase} ({comparison})",
    )


def explain_file(
    shap_row: Sequence[float] | np.ndarray,
    feature_row: pd.Series | Sequence[float] | np.ndarray,
    feature_names: list[str],
    reference_df: pd.DataFrame,
    k: int = 3,
) -> list[Reason]:
    """Return up to k top risk-increasing reasons plus the strongest risk-decreasing reason."""
    shap_arr = np.asarray(shap_row, dtype=float)
    if len(shap_arr) != len(feature_names):
        raise ValueError("shap_row length must match feature_names length")

    def _get_val(idx: int, name: str) -> float:
        if isinstance(feature_row, pd.Series):
            return float(feature_row[name])
        return float(feature_row[idx])

    reasons: list[Reason] = []
    pos_order = np.argsort(-shap_arr, kind="mergesort")
    for idx in pos_order:
        if shap_arr[idx] <= 0.0 or len(reasons) >= k:
            break
        name = feature_names[int(idx)]
        val = _get_val(int(idx), name)
        if np.isnan(val) or _is_constant_in_reference(name, val, reference_df):
            continue
        reasons.append(
            _format_feature_reason(name, val, float(shap_arr[idx]), reference_df)
        )

    neg_order = np.argsort(shap_arr, kind="mergesort")
    for idx in neg_order:
        if shap_arr[idx] >= 0.0:
            break
        name = feature_names[int(idx)]
        val = _get_val(int(idx), name)
        if np.isnan(val) or _is_constant_in_reference(name, val, reference_df):
            continue
        reasons.append(
            _format_feature_reason(name, val, float(shap_arr[idx]), reference_df)
        )
        break

    return reasons


def _function_flags(fn: Any) -> list[str]:
    """Return human-readable risk flags for a Lizard FunctionInfo object."""
    flags: list[str] = []
    if fn.cyclomatic_complexity > MAX_CCN_FLAG:
        flags.append(f"high_ccn>{MAX_CCN_FLAG}")
    if fn.nloc > MAX_NLOC_FLAG:
        flags.append(f"long_function>{MAX_NLOC_FLAG}")
    if fn.parameter_count > MAX_PARAMS_FLAG:
        flags.append(f"many_params>{MAX_PARAMS_FLAG}")
    return flags


def risky_functions(
    repo_path: Path,
    commit_hash: str,
    file_path: str,
    top_n: int = 5,
) -> list[FunctionRisk]:
    """Analyze file_path as of commit_hash with Lizard and return top_n functions by (ccn, nloc)."""
    code = run_git(["show", f"{commit_hash}:{file_path}"], cwd=repo_path)
    info = lizard.analyze_file.analyze_source_code(file_path, code)
    ranked = sorted(
        info.function_list,
        key=lambda fn: (fn.cyclomatic_complexity, fn.nloc),
        reverse=True,
    )
    return [
        FunctionRisk(
            name=str(fn.name),
            start_line=int(fn.start_line),
            end_line=int(fn.end_line),
            ccn=int(fn.cyclomatic_complexity),
            nloc=int(fn.nloc),
            parameter_count=int(fn.parameter_count),
            flags=_function_flags(fn),
        )
        for fn in ranked[:top_n]
    ]


def global_importance(
    shap_explanation: shap.Explanation,
    feature_names: list[str],
) -> pd.DataFrame:
    """Return mean absolute SHAP contribution per feature sorted descending."""
    vals = np.asarray(shap_explanation.values, dtype=float)
    if vals.ndim != 2 or vals.shape[1] != len(feature_names):
        raise ValueError("shap_explanation values shape does not match feature_names")

    mean_abs = np.mean(np.abs(vals), axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return df.sort_values("mean_abs_shap", ascending=False, kind="mergesort").reset_index(drop=True)


def save_summary_plot(
    shap_explanation: shap.Explanation,
    X: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Save a SHAP beeswarm summary plot to out_path using matplotlib Agg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(np.asarray(shap_explanation.values, dtype=float), X, show=False)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close("all")
    return out_path


def rank_repo(
    repo_path: Path,
    name: str,
    cutoff: datetime | None = None,
    top_n: int = 20,
    models_dir: Path = Path("data/models"),
    reports_dir: Path = Path("data/reports"),
    keep_generated: bool = False,
) -> list[dict[str, Any]]:
    """Score, explain, and rank source files in repo_path at cutoff using a saved model."""
    cutoff_utc = _ensure_utc(cutoff) if cutoff is not None else datetime.now(timezone.utc)
    model, meta = load_model(name, models_dir=models_dir)
    feature_names: list[str] = list(meta["features"])

    snapshot = snapshot_commit(repo_path, cutoff_utc)
    raw_features = build_feature_table(repo_path=repo_path, cutoff=cutoff_utc)

    if keep_generated:
        features_df = raw_features
    else:
        logger.info("%s", format_dropped_generated_summary(raw_features))
        features_df = drop_generated(raw_features)

    if features_df.empty:
        raise RuntimeError(f"No non-generated source files remain to rank in {repo_path}")

    missing_cols = [col for col in feature_names if col not in features_df.columns]
    if missing_cols:
        raise KeyError(f"Model expects features missing from feature table: {missing_cols}")

    X = features_df[feature_names]
    probs = model.predict_proba(X)[:, 1]
    shap_exp = compute_shap(model, X)
    shap_vals = np.asarray(shap_exp.values, dtype=float)

    order = np.argsort(-probs, kind="mergesort")
    full_ranking: list[dict[str, Any]] = []
    for rank_pos, idx in enumerate(order, start=1):
        row = features_df.iloc[int(idx)]
        file_path = str(row["file_path"])
        reasons = explain_file(
            shap_vals[int(idx)],
            row,
            feature_names,
            features_df,
            k=3,
        )
        functions = risky_functions(repo_path, snapshot, file_path, top_n=5)
        nloc_raw = row.get("nloc") if hasattr(row, "get") else row["nloc"] if "nloc" in row else None
        nloc_val = int(round(float(nloc_raw))) if nloc_raw is not None and pd.notna(nloc_raw) else None
        full_ranking.append(
            {
                "rank": rank_pos,
                "file_path": file_path,
                "risk_score": float(probs[int(idx)]),
                "nloc": nloc_val,
                "reasons": [asdict(r) for r in reasons],
                "functions": [asdict(fn) for fn in functions],
            }
        )

    reports_dir.mkdir(parents=True, exist_ok=True)
    ranking_path = reports_dir / f"{name}_ranking.json"
    ranking_path.write_text(json.dumps(full_ranking, indent=2), encoding="utf-8")
    logger.info("Wrote full ranking (%d files) to %s", len(full_ranking), ranking_path)

    return full_ranking[:top_n]


def _is_heuristic_ignored(path: str) -> bool:
    """Return True if path resides inside heuristic-only ignored vendor/migration folders."""
    parts = PurePosixPath(_normalize_repo_path(path)).parts[:-1]
    return any(part.lower() in HEURISTIC_EXTRA_EXCLUDED_DIRS for part in parts)


def rank_heuristic(
    repo_path: Path,
    cutoff: datetime | None = None,
    top_n: int = 100_000,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    cache_dir: Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_process: Callable[[Any], None] | None = None,
) -> list[dict[str, Any]]:
    """Rank repository files at HEAD without labels or ML training via unweighted signal percentiles."""
    from backend.pipeline.mine import build_commit_table, list_snapshot_blobs

    commits_df = build_commit_table(
        repo_path=repo_path,
        cache_dir=cache_dir,
        cancel_check=cancel_check,
        on_process=on_process,
    )
    if cancel_check is not None and cancel_check():
        raise InterruptedError("Operation cancelled during heuristic ranking.")

    if cutoff is not None:
        cutoff_utc = _ensure_utc(cutoff)
        snapshot = snapshot_commit(repo_path, cutoff_utc)
    else:
        snapshot = run_git(["rev-parse", "--verify", "HEAD"], cwd=repo_path)
        latest_raw = run_git(["log", "-1", "--format=%cI", snapshot], cwd=repo_path)
        latest_dt = datetime.fromisoformat(latest_raw)
        if latest_dt.tzinfo is None:
            latest_dt = latest_dt.replace(tzinfo=timezone.utc)
        cutoff_utc = latest_dt.astimezone(timezone.utc) + timedelta(seconds=1)

    blobs = [
        (fp, sha)
        for fp, sha in list_snapshot_blobs(repo_path, snapshot, extensions=(".py",))
        if not _is_heuristic_ignored(fp)
    ]
    if not blobs:
        raise RuntimeError(f"No non-excluded Python source files found at HEAD in {repo_path}")

    lizard_db = (
        (cache_dir / f"{repo_path.name}_lizard_v{FEATURE_SCHEMA_VERSION}.sqlite")
        if cache_dir is not None
        else None
    )
    raw_features, _stats = build_feature_table_from_commits(
        repo_path=repo_path,
        commits_df=commits_df,
        cutoff=cutoff_utc,
        lookback_days=lookback_days,
        extensions=(".py",),
        lizard_db_path=lizard_db,
        snapshot_hash=snapshot,
        file_blobs=blobs,
    )
    features_df = drop_generated(raw_features).reset_index(drop=True)
    if features_df.empty:
        raise RuntimeError(f"No non-generated source files remain to rank in {repo_path}")

    active_signals: list[str] = []
    pct_columns: dict[str, np.ndarray] = {}
    for col in HEURISTIC_SIGNAL_COLUMNS:
        if col not in features_df.columns:
            continue
        series = pd.to_numeric(features_df[col], errors="coerce").fillna(0.0)
        if col == "prior_bugfixes" and series.nunique() <= 1:
            continue
        active_signals.append(col)
        pct_columns[col] = (series.rank(pct=True, method="average") * 100.0).to_numpy(dtype=float)

    if not active_signals:
        raise RuntimeError("No heuristic ranking signals available in feature table")

    pct_matrix = np.column_stack([pct_columns[col] for col in active_signals])
    scores = np.mean(pct_matrix, axis=1) / 100.0

    # Deterministic tie-breaking via descending score then descending nloc.
    nloc_tie = pd.to_numeric(features_df["nloc"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    order = sorted(
        range(len(features_df)),
        key=lambda i: (-float(scores[i]), -float(nloc_tie[i]), str(features_df.iloc[i]["file_path"])),
    )

    full_ranking: list[dict[str, Any]] = []
    for rank_pos, idx in enumerate(order, start=1):
        row = features_df.iloc[idx]
        file_path = str(row["file_path"])

        signal_candidates = sorted(
            range(len(active_signals)),
            key=lambda s_idx: (-float(pct_matrix[idx, s_idx]), active_signals[s_idx]),
        )
        reasons: list[dict[str, Any]] = []
        for s_idx in signal_candidates:
            if len(reasons) >= 3:
                break
            col_name = active_signals[s_idx]
            raw_val = float(row[col_name]) if pd.notna(row[col_name]) else float("nan")
            if np.isnan(raw_val) or _is_constant_in_reference(col_name, raw_val, features_df):
                continue
            reasons.append(
                asdict(
                    _format_feature_reason(
                        col_name,
                        raw_val,
                        max(0.01, float(pct_matrix[idx, s_idx]) / 100.0),
                        features_df,
                    )
                )
            )

        functions = risky_functions(repo_path, snapshot, file_path, top_n=5)
        nloc_raw = row["nloc"] if "nloc" in row else None
        nloc_val = int(round(float(nloc_raw))) if nloc_raw is not None and pd.notna(nloc_raw) else None
        full_ranking.append(
            {
                "rank": rank_pos,
                "file_path": file_path,
                "risk_score": float(scores[idx]),
                "nloc": nloc_val,
                "reasons": reasons,
                "functions": [asdict(fn) for fn in functions],
            }
        )

    return full_ranking[:top_n]


def _format_rank_report(ranked: list[dict[str, Any]], name: str) -> str:
    """Format the ranked files, reasons, and top 3 risky functions for CLI output."""
    lines = [f"Top {len(ranked)} highest-risk files ({name}):"]
    for item in ranked:
        lines.append(
            f"\n#{item['rank']:2d} | {item['file_path']} | risk={item['risk_score']:.3f}"
        )
        lines.append("  Reasons:")
        for r in item["reasons"]:
            lines.append(f"    [{r['shap_value']:+.3f} log-odds, {r['direction']} risk] {r['text']}")
        if item["functions"]:
            lines.append("  Top functions:")
            for fn in item["functions"][:3]:
                flags_str = f" [{', '.join(fn['flags'])}]" if fn["flags"] else ""
                lines.append(
                    f"    - {fn['name']} (L{fn['start_line']}-{fn['end_line']}) "
                    f"ccn={fn['ccn']} nloc={fn['nloc']} params={fn['parameter_count']}{flags_str}"
                )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ranking files and computing global importance."""
    parser = argparse.ArgumentParser(
        description="Explain defect predictions with SHAP values and function complexity."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    rank_parser = subparsers.add_parser("rank", help="Score and explain files in a repository.")
    rank_parser.add_argument("repo_path", type=Path, help="Path to local git repository.")
    rank_parser.add_argument("--name", required=True, help="Saved model name under models dir.")
    rank_parser.add_argument("--top", type=int, default=20, help="Number of files to print (default: 20).")
    rank_parser.add_argument(
        "--cutoff",
        default=None,
        help="Optional cutoff date/timestamp in ISO format (default: current UTC time).",
    )
    rank_parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    rank_parser.add_argument("--reports-dir", type=Path, default=Path("data/reports"))
    rank_parser.add_argument(
        "--keep-generated",
        action="store_true",
        help="Include generated lookup/data files instead of filtering them out.",
    )

    imp_parser = subparsers.add_parser(
        "importance",
        help="Compute global mean |SHAP| feature importance and save summary plot.",
    )
    imp_parser.add_argument("--name", required=True, help="Saved model name under models dir.")
    imp_parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset CSV path (default: data/features/<name>_dataset.csv).",
    )
    imp_parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    imp_parser.add_argument("--reports-dir", type=Path, default=Path("data/reports"))
    imp_parser.add_argument(
        "--keep-generated",
        action="store_true",
        help="Include generated lookup/data files instead of filtering them out.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run rank or importance subcommand from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    if args.command == "rank":
        if not args.repo_path.is_dir():
            raise FileNotFoundError(f"Repository directory does not exist: {args.repo_path}")
        cutoff_dt = _parse_cutoff_date(args.cutoff) if args.cutoff else None
        ranked = rank_repo(
            repo_path=args.repo_path,
            name=args.name,
            cutoff=cutoff_dt,
            top_n=args.top,
            models_dir=args.models_dir,
            reports_dir=args.reports_dir,
            keep_generated=args.keep_generated,
        )
        print(_format_rank_report(ranked, args.name))
        return 0

    if args.command == "importance":
        model, meta = load_model(args.name, models_dir=args.models_dir)
        feature_names: list[str] = list(meta["features"])
        dataset_path = args.dataset or (Path("data/features") / f"{args.name}_dataset.csv")
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset CSV not found for importance: {dataset_path}")

        df = pd.read_csv(dataset_path)
        if not args.keep_generated and {"file_path", "nloc", "n_functions"}.issubset(df.columns):
            print(format_dropped_generated_summary(df))
            df = drop_generated(df)

        X = df[feature_names]
        shap_exp = compute_shap(model, X)
        imp_df = global_importance(shap_exp, feature_names)
        plot_path = save_summary_plot(
            shap_exp,
            X,
            args.reports_dir / f"{args.name}_shap_summary.png",
        )
        print(f"Global SHAP importance ({args.name}, {len(X)} rows):")
        print(imp_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\nSaved summary plot to {plot_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
