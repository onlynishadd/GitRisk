from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path, PurePosixPath
import re
from typing import Any, Callable

import lizard
import pandas as pd
from pydriller import ModificationType, Repository

from backend.pipeline.ingest import run_git

logger = logging.getLogger(__name__)
# Silence PyDriller's per-commit INFO logs when CLI basicConfig(level=INFO) is enabled.
logging.getLogger("pydriller").setLevel(logging.WARNING)

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        "tests",
        "test",
        "doc",
        "docs",
        "example",
        "examples",
        "benchmark",
        "benchmarks",
        "demo",
        "demos",
        "sample",
        "samples",
        "tutorial",
        "tutorials",
        "packages",
        "vendor",
        "_vendor",
        "third_party",
    }
)
EXCLUDED_NAMES: frozenset[str] = frozenset({"setup.py", "conftest.py"})
MAX_FILES_PER_COMMIT: int = 50
MAX_FILE_BYTES: int = 300 * 1024
# Bump this version whenever any feature column or its definition changes.
FEATURE_SCHEMA_VERSION: int = 5

UNICODE_DATA_DIRS: frozenset[str] = frozenset({"_unicode_data", "unicode_data"})
GENERATED_FILENAME_PATTERN: re.Pattern[str] = re.compile(
    r"(_emoji_codes|_codes|_data|_tables?)\.py$",
    re.IGNORECASE,
)
# Rules evaluated in order to identify generated lookup/data tables that distort nloc.
GENERATED_DATA_RULES: tuple[tuple[str, Callable[[PurePosixPath, int, int], bool]], ...] = (
    (
        "unicode_data_dir",
        lambda p, _nloc, _n_fn: any(part in UNICODE_DATA_DIRS for part in p.parts),
    ),
    (
        "generated_filename_no_functions",
        lambda p, _nloc, n_fn: n_fn == 0 and bool(GENERATED_FILENAME_PATTERN.search(p.name)),
    ),
    (
        "large_file_no_functions",
        lambda _p, nloc, n_fn: n_fn == 0 and nloc >= 500,
    ),
)

RAW_HISTORY_COLUMNS: list[str] = [
    "file_path",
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
]

HISTORY_COLUMNS: list[str] = [
    *RAW_HISTORY_COLUMNS,
    "churn_per_nloc",
    "recent_churn_share",
    "churn_trend",
    "bugfix_commit_ratio",
]

PRIOR_BUGFIX_COLUMNS: list[str] = [
    "file_path",
    "prior_bugfixes",
    "bugfixes_last_90d",
    "days_since_last_bugfix",
]

COMPLEXITY_COLUMNS: list[str] = [
    "file_path",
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

FLOAT_COMPLEXITY_COLUMNS: tuple[str, ...] = (
    "avg_ccn",
    "max_ccn",
    "sum_ccn",
    "max_params",
    "max_function_nloc",
    "avg_function_nloc",
)


def compute_complexity_metrics(file_path: str, source_code: str) -> dict[str, Any]:
    """Run Lizard on source_code and return complexity metrics (NaN when 0 functions)."""
    analysis = lizard.analyze_file.analyze_source_code(file_path, source_code)
    functions = analysis.function_list
    n_functions = len(functions)

    if n_functions == 0:
        return {
            "nloc": int(analysis.nloc),
            "n_functions": 0,
            "has_functions": 0,
            "avg_ccn": None,
            "max_ccn": None,
            "sum_ccn": None,
            "max_params": None,
            "max_function_nloc": None,
            "avg_function_nloc": None,
        }

    ccns = [fn.cyclomatic_complexity for fn in functions]
    fn_nlocs = [fn.nloc for fn in functions]
    params = [fn.parameter_count for fn in functions]
    sum_ccn = sum(ccns)
    return {
        "nloc": int(analysis.nloc),
        "n_functions": n_functions,
        "has_functions": 1,
        "avg_ccn": float(sum_ccn / n_functions),
        "max_ccn": float(max(ccns)),
        "sum_ccn": float(sum_ccn),
        "max_params": float(max(params)),
        "max_function_nloc": float(max(fn_nlocs)),
        "avg_function_nloc": float(sum(fn_nlocs) / n_functions),
    }


def normalize_complexity_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a complexity DataFrame with float64 NaN complexity columns when empty/missing."""
    if not rows:
        df = pd.DataFrame(columns=COMPLEXITY_COLUMNS)
    else:
        df = pd.DataFrame(rows, columns=COMPLEXITY_COLUMNS)
    for col in FLOAT_COMPLEXITY_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def _ensure_utc(cutoff: datetime) -> datetime:
    """Validate that cutoff is timezone-aware and normalize it to UTC."""
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("cutoff must be a timezone-aware datetime")
    return cutoff.astimezone(timezone.utc)


def _normalize_repo_path(path: str) -> str:
    """Normalize repository-relative paths to POSIX forward slashes."""
    # PyDriller/GitPython on Windows can emit backslashes; git ls-tree always uses '/'.
    return path.replace("\\", "/")


def is_excluded(path: str) -> bool:
    """Return True if path is a test/config file or resides inside an excluded directory."""
    p = PurePosixPath(_normalize_repo_path(path))
    if p.name in EXCLUDED_NAMES:
        return True
    if p.name.startswith("test_") or p.name.endswith("_test.py"):
        return True
    return any(part in EXCLUDED_DIRS for part in p.parts[:-1])


def is_generated_data(path: str, nloc: int, n_functions: int) -> bool:
    """Return True when a source file matches generated data-table heuristics."""
    p = PurePosixPath(_normalize_repo_path(path))
    return any(rule(p, nloc, n_functions) for _, rule in GENERATED_DATA_RULES)


def _is_included_source_file(path: str, extensions: tuple[str, ...]) -> bool:
    """Return True if path matches extensions and is not excluded."""
    normalized = _normalize_repo_path(path)
    if not normalized.endswith(extensions):
        return False
    return not is_excluded(normalized)


def snapshot_commit(repo_path: Path, cutoff: datetime, ref: str = "HEAD") -> str:
    """Return the last commit hash on ref strictly before cutoff."""
    cutoff_utc = _ensure_utc(cutoff)
    # Git's --before is inclusive (<=), so subtract 1 second for strict (< cutoff).
    strict_before = (cutoff_utc - timedelta(seconds=1)).isoformat()
    commit_hash = run_git(
        ["rev-list", "-1", f"--before={strict_before}", ref],
        cwd=repo_path,
    )
    if not commit_hash:
        raise RuntimeError(
            f"Repository {repo_path} has no commits before {cutoff_utc.isoformat()}"
        )
    return commit_hash


def list_source_files(
    repo_path: Path,
    commit_hash: str,
    extensions: tuple[str, ...] = (".py",),
) -> list[str]:
    """Return filtered repository-relative source file paths present at commit_hash."""
    raw = run_git(["ls-tree", "-r", "--name-only", commit_hash], cwd=repo_path)
    if not raw:
        return []

    files = [
        _normalize_repo_path(line.strip())
        for line in raw.splitlines()
        if line.strip()
    ]
    return sorted(f for f in files if _is_included_source_file(f, extensions))


def _new_file_stats() -> dict[str, Any]:
    """Create an empty accumulator dictionary for one file's commit history."""
    return {
        "commits": set(),
        "authors": set(),
        "authors_90d": set(),
        "author_commits": defaultdict(set),
        "cochanged_files": set(),
        "added": 0,
        "deleted": 0,
        "last_date": None,
        "commits_30d": set(),
        "churn_30d": 0,
        "churn_90d": 0,
    }


def _merge_file_stats(
    target: dict[str, Any],
    source: dict[str, Any],
    target_path: str | None = None,
) -> None:
    """Merge accumulated history from source into target (used on file rename)."""
    target["commits"].update(source["commits"])
    target["authors"].update(source["authors"])
    target["authors_90d"].update(source["authors_90d"])
    for author_id, commit_hashes in source["author_commits"].items():
        target["author_commits"][author_id].update(commit_hashes)
    target["cochanged_files"].update(source["cochanged_files"])
    if target_path:
        target["cochanged_files"].discard(target_path)
    target["added"] += source["added"]
    target["deleted"] += source["deleted"]
    target["commits_30d"].update(source["commits_30d"])
    target["churn_30d"] += source["churn_30d"]
    target["churn_90d"] += source["churn_90d"]
    if source["last_date"] is not None:
        if target["last_date"] is None or source["last_date"] > target["last_date"]:
            target["last_date"] = source["last_date"]


def _build_history_dataframe(
    stats: dict[str, dict[str, Any]],
    cutoff_utc: datetime,
) -> pd.DataFrame:
    """Convert per-file history accumulators into a normalized raw-history DataFrame."""
    rows: list[dict[str, Any]] = []
    for file_path, entry in stats.items():
        n_commits = len(entry["commits"])
        if n_commits == 0 or entry["last_date"] is None:
            continue
        churn = entry["added"] + entry["deleted"]
        days_since = max(0.0, (cutoff_utc - entry["last_date"]).total_seconds() / 86400.0)
        top_author_commits = max(
            (len(hashes) for hashes in entry["author_commits"].values()),
            default=0,
        )
        top_author_share = top_author_commits / n_commits if n_commits > 0 else 0.0
        rows.append(
            {
                "file_path": file_path,
                "n_commits": n_commits,
                "n_authors": len(entry["authors"]),
                "lines_added": entry["added"],
                "lines_deleted": entry["deleted"],
                "churn": churn,
                "avg_commit_size": churn / n_commits,
                "days_since_last_change": days_since,
                "commits_last_30d": len(entry["commits_30d"]),
                "churn_last_30d": entry["churn_30d"],
                "top_author_share": float(top_author_share),
                "n_authors_last_90d": len(entry["authors_90d"]),
                "churn_last_90d": int(entry["churn_90d"]),
                "n_cochanged_files": len(entry["cochanged_files"]),
            }
        )

    if not rows:
        return pd.DataFrame(columns=RAW_HISTORY_COLUMNS)
    return pd.DataFrame(rows, columns=RAW_HISTORY_COLUMNS)


def extract_history_features(
    repo_path: Path,
    cutoff: datetime,
    lookback_days: int = 180,
    extensions: tuple[str, ...] = (".py",),
) -> pd.DataFrame:
    """Extract per-file commit history features from [cutoff - lookback_days, cutoff)."""
    cutoff_utc = _ensure_utc(cutoff)
    since_dt = cutoff_utc - timedelta(days=lookback_days)
    to_dt = cutoff_utc - timedelta(seconds=1)
    recent_30d_start = cutoff_utc - timedelta(days=30)
    recent_90d_start = cutoff_utc - timedelta(days=90)

    stats: dict[str, dict[str, Any]] = defaultdict(_new_file_stats)
    skipped_mass_commits = 0

    for commit in Repository(
        str(repo_path),
        since=since_dt,
        to=to_dt,
        only_no_merge=True,
    ).traverse_commits():
        commit_dt = commit.committer_date
        if commit_dt.tzinfo is None:
            commit_dt = commit_dt.replace(tzinfo=timezone.utc)
        else:
            commit_dt = commit_dt.astimezone(timezone.utc)

        # Defense-in-depth guard so post-cutoff commits can never leak into features.
        if commit_dt >= cutoff_utc or commit_dt < since_dt:
            continue

        if len(commit.modified_files) > MAX_FILES_PER_COMMIT:
            skipped_mass_commits += 1
            continue

        commit_paths: set[str] = set()
        for mf in commit.modified_files:
            mf_new = _normalize_repo_path(mf.new_path) if mf.new_path else None
            mf_old = _normalize_repo_path(mf.old_path) if mf.old_path else None
            mf_path = mf_new or mf_old
            if mf_path:
                commit_paths.add(mf_path)

        for mf in commit.modified_files:
            old_path = _normalize_repo_path(mf.old_path) if mf.old_path else None
            new_path = _normalize_repo_path(mf.new_path) if mf.new_path else None

            if (
                mf.change_type == ModificationType.RENAME
                and old_path
                and new_path
                and old_path in stats
            ):
                prior = stats.pop(old_path)
                if new_path in stats:
                    _merge_file_stats(stats[new_path], prior, target_path=new_path)
                else:
                    prior["cochanged_files"].discard(new_path)
                    stats[new_path] = prior

            path = new_path or old_path
            if not path or not _is_included_source_file(path, extensions):
                continue

            entry = stats[path]
            entry["commits"].add(commit.hash)
            author_email = commit.author.email if commit.author and commit.author.email else ""
            if author_email:
                entry["authors"].add(author_email)
                entry["author_commits"][author_email].add(commit.hash)
                if commit_dt >= recent_90d_start:
                    entry["authors_90d"].add(author_email)
            added = int(mf.added_lines)
            deleted = int(mf.deleted_lines)
            entry["added"] += added
            entry["deleted"] += deleted

            if entry["last_date"] is None or commit_dt > entry["last_date"]:
                entry["last_date"] = commit_dt

            if commit_dt >= recent_30d_start:
                entry["commits_30d"].add(commit.hash)
                entry["churn_30d"] += added + deleted
            if commit_dt >= recent_90d_start:
                entry["churn_90d"] += added + deleted

            entry["cochanged_files"].update(other for other in commit_paths if other != path)

    logger.info(
        "Skipped %d commits modifying more than %d files.",
        skipped_mass_commits,
        MAX_FILES_PER_COMMIT,
    )

    return _build_history_dataframe(stats, cutoff_utc)


def parse_unix_utc(raw: str) -> datetime:
    """Parse a git Unix epoch timestamp string into a timezone-aware UTC datetime."""
    # Use %ct (epoch seconds) instead of %cI because old git commits can contain
    # malformed timezone offsets (e.g. +518:00 in psf/requests) that break fromisoformat.
    return datetime.fromtimestamp(int(raw.strip()), tz=timezone.utc)


def extract_prior_bugfix_features(
    repo_path: Path,
    cutoff: datetime,
    lookback_days: int = 180,
    extensions: tuple[str, ...] = (".py",),
) -> pd.DataFrame:
    """Extract pre-cutoff bug-fix counts and recency strictly from [T - lookback, T)."""
    # Local import breaks the circular dependency (labeling.py imports features.py).
    from backend.pipeline.labeling import is_bug_fix

    cutoff_utc = _ensure_utc(cutoff)
    since_dt = cutoff_utc - timedelta(days=lookback_days)
    to_dt = cutoff_utc - timedelta(seconds=1)
    recent_90d_start = cutoff_utc - timedelta(days=90)

    # Walk git log --name-status once to compute prior_bugfixes, bugfixes_last_90d,
    # and days_since_last_bugfix without duplicating PyDriller diff overhead.
    raw = run_git(
        [
            "log",
            "--no-merges",
            "--reverse",
            "--find-renames",
            "--name-status",
            f"--since={since_dt.isoformat()}",
            f"--before={to_dt.isoformat()}",
            "--format=%x1e%ct%x1f%B%x1f",
            "HEAD",
        ],
        cwd=repo_path,
    )
    if not raw:
        return pd.DataFrame(columns=PRIOR_BUGFIX_COLUMNS)

    bugfix_stats: dict[str, dict[str, Any]] = {}
    for record in raw.split("\x1e"):
        record = record.strip("\r\n")
        if not record:
            continue
        parts = record.split("\x1f", 2)
        if len(parts) < 2:
            continue
        if len(parts) == 2:
            parts.append("")

        commit_dt = parse_unix_utc(parts[0])
        if commit_dt < since_dt or commit_dt >= cutoff_utc:
            continue

        message = parts[1]
        status_lines = [line.strip() for line in parts[2].splitlines() if line.strip()]
        if len(status_lines) > MAX_FILES_PER_COMMIT:
            continue

        bugfix = is_bug_fix(message)
        touched_paths: set[str] = set()
        for line in status_lines:
            fields = line.split("\t")
            status = fields[0]
            if status.startswith("R") and len(fields) >= 3:
                old_path = _normalize_repo_path(fields[1])
                new_path = _normalize_repo_path(fields[2])
                if old_path in bugfix_stats:
                    prior = bugfix_stats.pop(old_path)
                    if new_path in bugfix_stats:
                        target = bugfix_stats[new_path]
                        target["total"] += prior["total"]
                        target["last_90d"] += prior["last_90d"]
                        if prior["last_dt"] is not None and (
                            target["last_dt"] is None or prior["last_dt"] > target["last_dt"]
                        ):
                            target["last_dt"] = prior["last_dt"]
                    else:
                        bugfix_stats[new_path] = prior
                path = new_path
            elif len(fields) >= 2:
                path = _normalize_repo_path(fields[1])
            else:
                continue

            if bugfix and _is_included_source_file(path, extensions):
                touched_paths.add(path)

        for path in touched_paths:
            entry = bugfix_stats.setdefault(
                path,
                {"total": 0, "last_90d": 0, "last_dt": None},
            )
            entry["total"] += 1
            if commit_dt >= recent_90d_start:
                entry["last_90d"] += 1
            if entry["last_dt"] is None or commit_dt > entry["last_dt"]:
                entry["last_dt"] = commit_dt

    if not bugfix_stats:
        return pd.DataFrame(columns=PRIOR_BUGFIX_COLUMNS)

    rows = []
    for file_path, entry in bugfix_stats.items():
        if entry["last_dt"] is None:
            days_since = float(lookback_days)
        else:
            raw_days = (cutoff_utc - entry["last_dt"]).total_seconds() / 86400.0
            days_since = min(float(lookback_days), max(0.0, raw_days))
        rows.append(
            {
                "file_path": file_path,
                "prior_bugfixes": int(entry["total"]),
                "bugfixes_last_90d": int(entry["last_90d"]),
                "days_since_last_bugfix": float(days_since),
            }
        )
    return pd.DataFrame(rows, columns=PRIOR_BUGFIX_COLUMNS)


def extract_complexity_features(
    repo_path: Path,
    commit_hash: str,
    files: list[str],
) -> pd.DataFrame:
    """Analyze each file as of commit_hash with Lizard and return complexity metrics."""
    rows: list[dict[str, Any]] = []

    for file_path in files:
        blob_ref = f"{commit_hash}:{file_path}"
        size_raw = run_git(["cat-file", "-s", blob_ref], cwd=repo_path)
        if int(size_raw) > MAX_FILE_BYTES:
            logger.info("Skipping %s (%s bytes > %d limit).", file_path, size_raw, MAX_FILE_BYTES)
            continue

        source_code = run_git(["show", blob_ref], cwd=repo_path)
        metrics = compute_complexity_metrics(file_path, source_code)
        rows.append({"file_path": file_path, **metrics})

    return normalize_complexity_df(rows)


def _get_file_age_days(
    repo_path: Path,
    file_path: str,
    cutoff: datetime,
    fallback_days: int,
) -> float:
    """Return days since the first commit that added file_path strictly before cutoff."""
    cutoff_utc = _ensure_utc(cutoff)
    strict_before = (cutoff_utc - timedelta(seconds=1)).isoformat()
    # Use %at (Unix epoch seconds) so malformed timezone offsets in old git commits
    # cannot trigger datetime.fromisoformat ValueErrors.
    raw = run_git(
        [
            "log",
            "--diff-filter=A",
            "--follow",
            f"--before={strict_before}",
            "--format=%at",
            "--",
            file_path,
        ],
        cwd=repo_path,
    )
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return float(fallback_days)

    dates = [datetime.fromtimestamp(int(line), tz=timezone.utc) for line in lines]

    first_dt = min(dates)
    return max(0.0, (cutoff_utc - first_dt).total_seconds() / 86400.0)


def _filter_generated_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Drop generated-data rows from a feature table after complexity extraction."""
    if table.empty:
        return table
    keep_mask = [
        not is_generated_data(
            str(fp),
            0 if pd.isna(nloc) else int(nloc),
            0 if pd.isna(n_fn) else int(n_fn),
        )
        for fp, nloc, n_fn in zip(
            table["file_path"],
            table["nloc"],
            table["n_functions"],
        )
    ]
    n_dropped = len(keep_mask) - sum(keep_mask)
    if n_dropped > 0:
        logger.info("Dropped %d generated-data file(s) during feature extraction.", n_dropped)
    return table.loc[keep_mask].reset_index(drop=True)


def _assemble_feature_table(
    files: list[str],
    complexity: pd.DataFrame,
    history: pd.DataFrame,
    prior_bugfixes: pd.DataFrame,
    file_ages: list[float],
    cutoff_utc: datetime,
    lookback_days: int,
) -> pd.DataFrame:
    """Assemble and type-normalize the final per-file feature table for one cutoff."""
    base = pd.DataFrame({"file_path": files})
    table = base.merge(complexity, on="file_path", how="left")
    table = table.merge(history, on="file_path", how="left")
    table = table.merge(prior_bugfixes, on="file_path", how="left")

    table["has_functions"] = table["has_functions"].fillna(0).astype(int)
    int_count_cols = [
        "n_commits",
        "n_authors",
        "n_authors_last_90d",
        "lines_added",
        "lines_deleted",
        "churn",
        "commits_last_30d",
        "churn_last_30d",
        "churn_last_90d",
        "n_cochanged_files",
        "prior_bugfixes",
        "bugfixes_last_90d",
    ]
    table[int_count_cols] = table[int_count_cols].fillna(0).astype(int)
    table["avg_commit_size"] = table["avg_commit_size"].fillna(0.0).astype(float)
    table["top_author_share"] = table["top_author_share"].fillna(0.0).astype(float)
    table["days_since_last_change"] = (
        table["days_since_last_change"].fillna(float(lookback_days)).astype(float)
    )
    table["days_since_last_bugfix"] = (
        table["days_since_last_bugfix"].fillna(float(lookback_days)).astype(float)
    )
    safe_nloc = table["nloc"].fillna(0.0).clip(lower=1.0)
    safe_churn = table["churn"].clip(lower=1).astype(float)
    table["churn_per_nloc"] = (table["churn"].astype(float) / safe_nloc).astype(float)
    table["recent_churn_share"] = (
        table["churn_last_30d"].astype(float) / safe_churn
    ).astype(float)
    table["churn_trend"] = (
        table["churn_last_30d"].astype(float)
        / (table["churn_last_90d"].astype(float) + 1.0)
    ).astype(float)
    table["bugfix_commit_ratio"] = (
        (
            table["prior_bugfixes"].astype(float)
            / table["n_commits"].clip(lower=1).astype(float)
        )
        .where(table["n_commits"] > 0, 0.0)
        .astype(float)
    )
    table["file_age_days"] = file_ages
    table["cutoff"] = cutoff_utc.date().isoformat()
    # Filter generated data tables after complexity metrics are available, before labels attach.
    return _filter_generated_rows(table)


def extract_history_from_commits(
    commits_df: pd.DataFrame,
    cutoff: datetime,
    lookback_days: int = 180,
    extensions: tuple[str, ...] = (".py",),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute history and prior-bugfix DataFrames strictly before cutoff from commits_df."""
    cutoff_utc = _ensure_utc(cutoff)
    if commits_df.empty:
        return (
            pd.DataFrame(columns=RAW_HISTORY_COLUMNS),
            pd.DataFrame(columns=PRIOR_BUGFIX_COLUMNS),
        )

    since_dt = cutoff_utc - timedelta(days=lookback_days)
    recent_30d_start = cutoff_utc - timedelta(days=30)
    recent_90d_start = cutoff_utc - timedelta(days=90)

    window_df = commits_df[
        (commits_df["commit_date"] >= pd.Timestamp(since_dt))
        & (commits_df["commit_date"] < pd.Timestamp(cutoff_utc))
        & (~commits_df["is_mass_commit"].astype(bool))
    ]

    commit_files: dict[str, set[str]] = defaultdict(set)
    for row in window_df.itertuples(index=False):
        row_old = row.old_path if isinstance(row.old_path, str) and row.old_path else None
        row_new = row.file_path if isinstance(row.file_path, str) and row.file_path else None
        row_path = row_new or row_old
        if row_path:
            commit_files[row.commit_hash].add(row_path)

    stats: dict[str, dict[str, Any]] = defaultdict(_new_file_stats)
    bugfix_stats: dict[str, dict[str, Any]] = {}

    for row in window_df.itertuples(index=False):
        old_path = row.old_path if isinstance(row.old_path, str) and row.old_path else None
        new_path = row.file_path if isinstance(row.file_path, str) and row.file_path else None
        commit_dt = row.commit_date.to_pydatetime()

        # Replicate legacy rename carryover: move stats from old_path to new_path
        # in chronological order (git log --numstat -M uses the same -M rename detection
        # that PyDriller and git log --name-status --find-renames use).
        if old_path and new_path:
            if old_path in stats:
                prior = stats.pop(old_path)
                if new_path in stats:
                    _merge_file_stats(stats[new_path], prior, target_path=new_path)
                else:
                    prior["cochanged_files"].discard(new_path)
                    stats[new_path] = prior
            if old_path in bugfix_stats:
                prior_bf = bugfix_stats.pop(old_path)
                if new_path in bugfix_stats:
                    target = bugfix_stats[new_path]
                    target["total"] += prior_bf["total"]
                    target["last_90d"] += prior_bf["last_90d"]
                    if prior_bf["last_dt"] is not None and (
                        target["last_dt"] is None or prior_bf["last_dt"] > target["last_dt"]
                    ):
                        target["last_dt"] = prior_bf["last_dt"]
                else:
                    bugfix_stats[new_path] = prior_bf

        path = new_path or old_path
        if not path or not _is_included_source_file(path, extensions):
            continue

        entry = stats[path]
        entry["commits"].add(row.commit_hash)
        if row.author_email:
            entry["authors"].add(row.author_email)
            entry["author_commits"][row.author_email].add(row.commit_hash)
            if commit_dt >= recent_90d_start:
                entry["authors_90d"].add(row.author_email)
        added = int(row.added)
        deleted = int(row.deleted)
        entry["added"] += added
        entry["deleted"] += deleted
        if entry["last_date"] is None or commit_dt > entry["last_date"]:
            entry["last_date"] = commit_dt
        if commit_dt >= recent_30d_start:
            entry["commits_30d"].add(row.commit_hash)
            entry["churn_30d"] += added + deleted
        if commit_dt >= recent_90d_start:
            entry["churn_90d"] += added + deleted
        cochanged = commit_files.get(row.commit_hash)
        if cochanged:
            entry["cochanged_files"].update(other for other in cochanged if other != path)

        if bool(row.is_bug_fix):
            bf_entry = bugfix_stats.setdefault(
                path,
                {"total": 0, "last_90d": 0, "last_dt": None},
            )
            bf_entry["total"] += 1
            if commit_dt >= recent_90d_start:
                bf_entry["last_90d"] += 1
            if bf_entry["last_dt"] is None or commit_dt > bf_entry["last_dt"]:
                bf_entry["last_dt"] = commit_dt

    bf_rows: list[dict[str, Any]] = []
    for file_path, bf_entry in bugfix_stats.items():
        if bf_entry["last_dt"] is None:
            days_since_bf = float(lookback_days)
        else:
            raw_days = (cutoff_utc - bf_entry["last_dt"]).total_seconds() / 86400.0
            days_since_bf = min(float(lookback_days), max(0.0, raw_days))
        bf_rows.append(
            {
                "file_path": file_path,
                "prior_bugfixes": int(bf_entry["total"]),
                "bugfixes_last_90d": int(bf_entry["last_90d"]),
                "days_since_last_bugfix": float(days_since_bf),
            }
        )

    history_df = _build_history_dataframe(stats, cutoff_utc)
    prior_bf_df = (
        pd.DataFrame(bf_rows, columns=PRIOR_BUGFIX_COLUMNS)
        if bf_rows
        else pd.DataFrame(columns=PRIOR_BUGFIX_COLUMNS)
    )
    return history_df, prior_bf_df


def compute_file_age_from_commits(
    commits_df: pd.DataFrame,
    files: list[str],
    cutoff: datetime,
    fallback_days: int,
) -> list[float]:
    """Compute file_age_days for each file from pre-cutoff commits (following renames)."""
    cutoff_utc = _ensure_utc(cutoff)
    if commits_df.empty:
        return [float(fallback_days) for _ in files]

    # Note: legacy _get_file_age_days queried `git log --diff-filter=A --follow --format=%at`
    # which checks committer date in --before and returns author date (%at).
    pre_df = commits_df[commits_df["commit_date"] < pd.Timestamp(cutoff_utc)]
    first_seen: dict[str, datetime] = {}

    for row in pre_df.itertuples(index=False):
        old_path = row.old_path if isinstance(row.old_path, str) and row.old_path else None
        new_path = row.file_path if isinstance(row.file_path, str) and row.file_path else None
        author_dt = row.author_date.to_pydatetime()

        if old_path and new_path and old_path in first_seen:
            ancestor_dt = first_seen[old_path]
            if new_path not in first_seen or ancestor_dt < first_seen[new_path]:
                first_seen[new_path] = ancestor_dt

        if new_path:
            if new_path not in first_seen or author_dt < first_seen[new_path]:
                first_seen[new_path] = author_dt

    ages: list[float] = []
    for file_path in files:
        if file_path in first_seen:
            ages.append(max(0.0, (cutoff_utc - first_seen[file_path]).total_seconds() / 86400.0))
        else:
            ages.append(float(fallback_days))
    return ages


def build_feature_table_from_commits(
    repo_path: Path,
    commits_df: pd.DataFrame,
    cutoff: datetime,
    lookback_days: int = 180,
    extensions: tuple[str, ...] = (".py",),
    lizard_db_path: Path | None = None,
    snapshot_hash: str | None = None,
    file_blobs: list[tuple[str, str]] | None = None,
    add_history: dict[str, list[tuple[datetime, datetime]]] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build per-file features for cutoff using the pre-mined commit table and Lizard SQLite cache."""
    from backend.pipeline.mine import extract_complexity_cached, list_snapshot_blobs

    cutoff_utc = _ensure_utc(cutoff)
    snapshot = snapshot_hash or snapshot_commit(repo_path, cutoff_utc)
    blobs = (
        file_blobs
        if file_blobs is not None
        else list_snapshot_blobs(repo_path, snapshot, extensions)
    )
    if not blobs:
        raise RuntimeError(
            f"No matching source files found at snapshot {snapshot[:8]} in {repo_path}"
        )

    files = [fp for fp, _ in blobs]
    complexity, hits, misses = extract_complexity_cached(
        repo_path=repo_path,
        file_blobs=blobs,
        db_path=lizard_db_path,
    )
    history, prior_bugfixes = extract_history_from_commits(
        commits_df=commits_df,
        cutoff=cutoff_utc,
        lookback_days=lookback_days,
        extensions=extensions,
    )
    if add_history is not None:
        file_ages = []
        for file_path in files:
            # Match legacy `--before=(cutoff - 1s)` committer-date filter + `%at` author date.
            pre_adds = [
                at_dt
                for ct_dt, at_dt in add_history.get(file_path, [])
                if ct_dt < cutoff_utc
            ]
            if pre_adds:
                first_dt = min(pre_adds)
                file_ages.append(max(0.0, (cutoff_utc - first_dt).total_seconds() / 86400.0))
            else:
                file_ages.append(float(lookback_days))
    else:
        file_ages = compute_file_age_from_commits(
            commits_df=commits_df,
            files=files,
            cutoff=cutoff_utc,
            fallback_days=lookback_days,
        )
    table = _assemble_feature_table(
        files=files,
        complexity=complexity,
        history=history,
        prior_bugfixes=prior_bugfixes,
        file_ages=file_ages,
        cutoff_utc=cutoff_utc,
        lookback_days=lookback_days,
    )
    return table, {"lizard_hits": hits, "lizard_misses": misses}


def build_feature_table(
    repo_path: Path,
    cutoff: datetime,
    lookback_days: int = 180,
    extensions: tuple[str, ...] = (".py",),
) -> pd.DataFrame:
    """Build the full per-file feature DataFrame anchored strictly before cutoff."""
    cutoff_utc = _ensure_utc(cutoff)
    snapshot = snapshot_commit(repo_path, cutoff_utc)
    files = list_source_files(repo_path, snapshot, extensions)
    if not files:
        raise RuntimeError(
            f"No matching source files found at snapshot {snapshot[:8]} in {repo_path}"
        )

    complexity = extract_complexity_features(repo_path, snapshot, files)
    history = extract_history_features(repo_path, cutoff_utc, lookback_days, extensions)
    prior_bugfixes = extract_prior_bugfix_features(
        repo_path,
        cutoff_utc,
        lookback_days,
        extensions,
    )
    file_ages = [
        _get_file_age_days(repo_path, file_path, cutoff_utc, lookback_days)
        for file_path in files
    ]
    return _assemble_feature_table(
        files=files,
        complexity=complexity,
        history=history,
        prior_bugfixes=prior_bugfixes,
        file_ages=file_ages,
        cutoff_utc=cutoff_utc,
        lookback_days=lookback_days,
    )


def _parse_cutoff_date(value: str) -> datetime:
    """Parse an ISO date or datetime string into a timezone-aware UTC datetime."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the feature extraction CLI."""
    parser = argparse.ArgumentParser(
        description="Extract leakage-free file-level features as of a cutoff date."
    )
    parser.add_argument(
        "repo_path",
        type=Path,
        help="Path to the local git repository.",
    )
    parser.add_argument(
        "--cutoff",
        required=True,
        help="Cutoff date in ISO format (e.g. 2023-01-01).",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=180,
        help="History lookback window in days (default: 180).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output CSV path for the extracted feature table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run feature extraction from the command line and write the output CSV."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    if not args.repo_path.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {args.repo_path}")

    cutoff_dt = _parse_cutoff_date(args.cutoff)
    table = build_feature_table(
        repo_path=args.repo_path,
        cutoff=cutoff_dt,
        lookback_days=args.lookback,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"Wrote {len(table)} rows and {table.shape[1]} columns to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
