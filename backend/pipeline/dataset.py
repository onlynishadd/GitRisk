from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from backend.pipeline import features as features_module
from backend.pipeline.features import (
    COMPLEXITY_COLUMNS,
    EXCLUDED_DIRS,
    EXCLUDED_NAMES,
    HISTORY_COLUMNS,
    MAX_FILES_PER_COMMIT,
    PRIOR_BUGFIX_COLUMNS,
    _ensure_utc,
    _normalize_repo_path,
    build_feature_table,
    build_feature_table_from_commits,
    parse_unix_utc,
    snapshot_commit,
)
from backend.pipeline.ingest import get_commit_date_range, run_git
from backend.pipeline.labeling import (
    BUG_PATTERN,
    EXCLUDE_PATTERN,
    ISSUE_LINK,
    classify_message,
    label_files,
    label_files_from_commits,
)
from backend.pipeline.mine import (
    build_commit_table,
    fetch_file_add_history,
    list_snapshot_blobs,
)

logger = logging.getLogger(__name__)
logging.getLogger("pydriller").setLevel(logging.WARNING)


def make_cutoffs(
    first_date: datetime,
    last_date: datetime,
    lookback_days: int = 180,
    window_days: int = 90,
    step_days: int = 90,
) -> list[datetime]:
    """Generate UTC cutoff datetimes with full lookback and label windows inside bounds."""
    if lookback_days <= 0 or window_days <= 0 or step_days <= 0:
        raise ValueError("lookback_days, window_days, and step_days must be positive")

    first_utc = _ensure_utc(first_date)
    last_utc = _ensure_utc(last_date)

    cutoffs: list[datetime] = []
    t = first_utc + timedelta(days=lookback_days)
    while t + timedelta(days=window_days) <= last_utc:
        cutoffs.append(t)
        t += timedelta(days=step_days)
    return cutoffs


def label_config_hash(extensions: tuple[str, ...] = (".py",)) -> str:
    """Return a short SHA-1 digest of all label and feature-schema settings."""
    parts = [
        BUG_PATTERN.pattern,
        ISSUE_LINK.pattern,
        EXCLUDE_PATTERN.pattern,
        str(MAX_FILES_PER_COMMIT),
        str(features_module.FEATURE_SCHEMA_VERSION),
        repr(sorted(features_module.EXCLUDED_DIRS)),
        repr(sorted(features_module.EXCLUDED_NAMES)),
        repr([name for name, _ in features_module.GENERATED_DATA_RULES]),
        repr(tuple(extensions)),
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:8]


def _cutoff_cache_path(
    cache_dir: Path,
    repo_name: str,
    cutoff: datetime,
    lookback_days: int,
    window_days: int,
    config_hash: str | None = None,
) -> Path:
    """Build a deterministic CSV cache path including the label config hash."""
    stamp = cutoff.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lbl_hash = config_hash or label_config_hash()
    filename = (
        f"{repo_name}__{stamp}__lb{lookback_days}__w{window_days}__L{lbl_hash}.csv"
    )
    return cache_dir / filename


def write_cache_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame to a .tmp file and atomically replace the target path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _expected_dataset_columns() -> set[str]:
    """Return the full set of column names required in a valid cached cutoff CSV."""
    return {
        "file_path",
        *COMPLEXITY_COLUMNS[1:],
        *HISTORY_COLUMNS[1:],
        *PRIOR_BUGFIX_COLUMNS[1:],
        "file_age_days",
        "cutoff",
        "label",
        "n_bugfix_commits",
        "label_strict",
    }


def _load_valid_cache(
    cache_file: Path,
    expected_columns: set[str],
) -> pd.DataFrame | None:
    """Load a cached cutoff CSV if it has >=1 row and all expected columns."""
    try:
        df = pd.read_csv(cache_file)
    except Exception as exc:
        logger.warning("Failed to read cache %s (%s); recomputing.", cache_file, exc)
        return None

    missing = expected_columns - set(df.columns)
    if missing:
        logger.warning(
            "Cache %s is missing columns %s; recomputing.",
            cache_file,
            sorted(missing),
        )
        return None

    if len(df) < 1:
        logger.warning("Cache %s has 0 rows; recomputing.", cache_file)
        return None

    return df


def build_dataset_legacy(
    repo_path: Path,
    cutoffs: list[datetime],
    lookback_days: int = 180,
    window_days: int = 90,
    extensions: tuple[str, ...] = (".py",),
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Legacy per-cutoff PyDriller + git show dataset builder (kept for equivalence checks)."""
    if not cutoffs:
        return pd.DataFrame()

    cfg_hash = label_config_hash(extensions=extensions)
    logger.info("Using label config hash: %s (legacy)", cfg_hash)
    expected_cols = _expected_dataset_columns()
    total_cutoffs = len(cutoffs)
    total_start = time.monotonic()

    frames: list[pd.DataFrame] = []
    for idx, raw_cutoff in enumerate(cutoffs, start=1):
        cutoff_utc = _ensure_utc(raw_cutoff)
        cutoff_label = cutoff_utc.date().isoformat()
        cache_file = (
            _cutoff_cache_path(
                cache_dir,
                repo_path.name,
                cutoff_utc,
                lookback_days,
                window_days,
                config_hash=cfg_hash,
            )
            if cache_dir is not None
            else None
        )

        if cache_file is not None and cache_file.is_file():
            cached_df = _load_valid_cache(cache_file, expected_cols)
            if cached_df is not None:
                logger.info("[%d/%d] cutoff %s cached", idx, total_cutoffs, cutoff_label)
                frames.append(cached_df)
                continue

        cutoff_start = time.monotonic()
        features_df = build_feature_table(
            repo_path=repo_path,
            cutoff=cutoff_utc,
            lookback_days=lookback_days,
            extensions=extensions,
        )
        labels_df = label_files(
            repo_path=repo_path,
            window_start=cutoff_utc,
            window_end=cutoff_utc + timedelta(days=window_days),
            extensions=extensions,
        )

        merged = features_df.merge(labels_df, on="file_path", how="left")

        for col in ("label", "n_bugfix_commits", "label_strict"):
            merged[col] = merged[col].fillna(0).astype(int)
        merged["cutoff"] = cutoff_label

        if cache_file is not None:
            write_cache_atomic(merged, cache_file)

        elapsed = time.monotonic() - cutoff_start
        logger.info(
            "[%d/%d] cutoff %s computed in %.1f s",
            idx,
            total_cutoffs,
            cutoff_label,
            elapsed,
        )
        frames.append(merged)

    total_elapsed = time.monotonic() - total_start
    logger.info("Finished %d cutoffs (legacy) in %.1f s", total_cutoffs, total_elapsed)
    return pd.concat(frames, ignore_index=True)


def build_dataset(
    repo_path: Path,
    cutoffs: list[datetime],
    lookback_days: int = 180,
    window_days: int = 90,
    extensions: tuple[str, ...] = (".py",),
    cache_dir: Path | None = None,
    ref: str = "HEAD",
    cancel_check: Callable[[], bool] | None = None,
    on_process: Callable[[subprocess.Popen[Any] | None], None] | None = None,
) -> pd.DataFrame:
    """Build the time-window dataset using single-pass mining and blob-cached Lizard."""
    if not cutoffs:
        return pd.DataFrame()

    cfg_hash = label_config_hash(extensions=extensions)
    logger.info("Using label config hash: %s", cfg_hash)
    expected_cols = _expected_dataset_columns()
    total_cutoffs = len(cutoffs)
    total_start = time.monotonic()

    ref_sha = run_git(["rev-parse", ref], cwd=repo_path)
    cache_repo_key = repo_path.name if ref == "HEAD" else f"{repo_path.name}_{ref_sha[:12]}"

    mine_start = time.monotonic()
    if cancel_check is not None and cancel_check():
        raise InterruptedError("Operation cancelled.")
    commits_df = build_commit_table(
        repo_path=repo_path,
        cache_dir=cache_dir,
        ref=ref,
        cancel_check=cancel_check,
        on_process=on_process,
    )
    mine_elapsed = time.monotonic() - mine_start

    lizard_db_path = (
        cache_dir / f"{repo_path.name}_lizard_{features_module.FEATURE_SCHEMA_VERSION}.sqlite"
        if cache_dir is not None
        else None
    )

    # First check cutoff caches; only collect snapshots & file add-history when at least
    # one cutoff needs computation so warm-cache runs remain instant.
    pending_cutoffs: list[tuple[int, datetime, str, Path | None]] = []
    cached_frames: dict[int, pd.DataFrame] = {}
    for idx, raw_cutoff in enumerate(cutoffs, start=1):
        cutoff_utc = _ensure_utc(raw_cutoff)
        cutoff_label = cutoff_utc.date().isoformat()
        cache_file = (
            _cutoff_cache_path(
                cache_dir,
                cache_repo_key,
                cutoff_utc,
                lookback_days,
                window_days,
                config_hash=cfg_hash,
            )
            if cache_dir is not None
            else None
        )
        if cache_file is not None and cache_file.is_file():
            cached_df = _load_valid_cache(cache_file, expected_cols)
            if cached_df is not None:
                logger.info("[%d/%d] cutoff %s cached", idx, total_cutoffs, cutoff_label)
                cached_frames[idx] = cached_df
                continue
        pending_cutoffs.append((idx, cutoff_utc, cutoff_label, cache_file))

    snapshot_map: dict[int, tuple[str, list[tuple[str, str]]]] = {}
    add_history: dict[str, list[tuple[datetime, datetime]]] = {}
    if pending_cutoffs:
        file_latest_snapshot: dict[str, str] = {}
        for idx, cutoff_utc, _, _ in pending_cutoffs:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Operation cancelled.")
            snap = snapshot_commit(repo_path, cutoff_utc, ref=ref)
            blobs = list_snapshot_blobs(repo_path, snap, extensions)
            snapshot_map[idx] = (snap, blobs)
            for fp, _ in blobs:
                file_latest_snapshot[fp] = snap
        add_history = fetch_file_add_history(repo_path, file_latest_snapshot)

    frames: list[pd.DataFrame] = []
    features_elapsed = 0.0
    total_hits = 0
    total_misses = 0

    for idx, raw_cutoff in enumerate(cutoffs, start=1):
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Operation cancelled.")
        if idx in cached_frames:
            frames.append(cached_frames[idx])
            continue

        cutoff_utc = _ensure_utc(raw_cutoff)
        cutoff_label = cutoff_utc.date().isoformat()
        cache_file = (
            _cutoff_cache_path(
                cache_dir,
                cache_repo_key,
                cutoff_utc,
                lookback_days,
                window_days,
                config_hash=cfg_hash,
            )
            if cache_dir is not None
            else None
        )

        cutoff_start = time.monotonic()
        snap, blobs = snapshot_map[idx]
        features_df, liz_stats = build_feature_table_from_commits(
            repo_path=repo_path,
            commits_df=commits_df,
            cutoff=cutoff_utc,
            lookback_days=lookback_days,
            extensions=extensions,
            lizard_db_path=lizard_db_path,
            snapshot_hash=snap,
            file_blobs=blobs,
            add_history=add_history,
        )
        total_hits += liz_stats["lizard_hits"]
        total_misses += liz_stats["lizard_misses"]

        labels_df = label_files_from_commits(
            commits_df=commits_df,
            window_start=cutoff_utc,
            window_end=cutoff_utc + timedelta(days=window_days),
            extensions=extensions,
        )

        merged = features_df.merge(labels_df, on="file_path", how="left")
        for col in ("label", "n_bugfix_commits", "label_strict"):
            merged[col] = merged[col].fillna(0).astype(int)
        merged["cutoff"] = cutoff_label

        if cache_file is not None:
            write_cache_atomic(merged, cache_file)

        cutoff_elapsed = time.monotonic() - cutoff_start
        features_elapsed += cutoff_elapsed
        logger.info(
            "[%d/%d] cutoff %s computed in %.2f s",
            idx,
            total_cutoffs,
            cutoff_label,
            cutoff_elapsed,
        )
        frames.append(merged)

    total_elapsed = time.monotonic() - total_start
    logger.info(
        "Stage timings: mine=%.2f s | features=%.2f s | lizard(hits=%d, misses=%d) | total=%.2f s",
        mine_elapsed,
        features_elapsed,
        total_hits,
        total_misses,
        total_elapsed,
    )
    return pd.concat(frames, ignore_index=True)


def log_dataset_summary(df: pd.DataFrame) -> None:
    """Log per-cutoff and overall row counts, positive counts, and positive rates."""
    if df.empty:
        logger.info("Dataset is empty (0 rows).")
        return

    grouped = (
        df.groupby("cutoff", sort=True)["label"]
        .agg(rows="count", positives="sum", positive_rate="mean")
        .reset_index()
    )
    logger.info("Per-cutoff label summary:")
    for _, row in grouped.iterrows():
        logger.info(
            "  %s | rows=%4d | positives=%3d | rate=%.2f%%",
            row["cutoff"],
            int(row["rows"]),
            int(row["positives"]),
            float(row["positive_rate"]) * 100.0,
        )

    total_rows = len(df)
    total_positives = int(df["label"].sum())
    overall_rate = (total_positives / total_rows) * 100.0 if total_rows else 0.0
    logger.info(
        "Overall: rows=%d | positives=%d | positive_rate=%.2f%%",
        total_rows,
        total_positives,
        overall_rate,
    )


def _resolve_cutoff_timestamp(
    repo_name: str,
    cutoff_value: str,
    cutoff_date: str,
    window_days: int,
    cache_dir: Path | None,
) -> datetime:
    """Resolve the full UTC cutoff timestamp from CSV value, cache filename, or midnight."""
    if len(cutoff_value) > 10:
        dt = datetime.fromisoformat(cutoff_value)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    date_compact = cutoff_date.replace("-", "")
    stamp_pattern = re.compile(rf"^{re.escape(repo_name)}__({date_compact}T\d{{6}}Z)__")
    if cache_dir is not None and cache_dir.is_dir():
        candidates = sorted(
            cache_dir.glob(f"{repo_name}__{date_compact}T*__w{window_days}__*.csv")
        )
        if not candidates:
            candidates = sorted(cache_dir.glob(f"{repo_name}__{date_compact}T*.csv"))
        for candidate in candidates:
            match = stamp_pattern.match(candidate.name)
            if match:
                return datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(
                    tzinfo=timezone.utc
                )

    return datetime.fromisoformat(f"{cutoff_date}T00:00:00+00:00")


def inspect_file_labels(
    repo_path: Path,
    csv_path: Path,
    file_path: str,
    cutoff_date: str,
    window_days: int = 90,
    cache_dir: Path | None = None,
) -> tuple[bool, str]:
    """Independently verify one file's CSV bug-fix label against plain git log."""
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {repo_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV does not exist: {csv_path}")

    df = pd.read_csv(csv_path)
    normalized_file = _normalize_repo_path(file_path)
    mask = (df["file_path"].astype(str) == normalized_file) & (
        df["cutoff"].astype(str).str.slice(0, 10) == cutoff_date[:10]
    )
    matched = df.loc[mask]
    if matched.empty:
        return (
            False,
            f"Row not found in {csv_path} for file={normalized_file!r} cutoff={cutoff_date!r}",
        )

    row = matched.iloc[0]
    csv_label = int(row["label"])
    csv_bugfixes = int(row["n_bugfix_commits"])
    csv_prior = int(row["prior_bugfixes"])

    cutoff_utc = _resolve_cutoff_timestamp(
        repo_name=repo_path.name,
        cutoff_value=str(row["cutoff"]),
        cutoff_date=cutoff_date[:10],
        window_days=window_days,
        cache_dir=cache_dir or (csv_path.parent / "cache"),
    )
    until_utc = cutoff_utc + timedelta(days=window_days) - timedelta(seconds=1)

    raw = run_git(
        [
            "log",
            "--no-merges",
            f"--since={cutoff_utc.isoformat()}",
            f"--until={until_utc.isoformat()}",
            "--format=%H%x1f%ct%x1f%s%x1f%b%x1e",
            "--",
            normalized_file,
        ],
        cwd=repo_path,
    )

    lines: list[str] = [
        f"CSV row: file={normalized_file} cutoff={cutoff_date[:10]} "
        f"(resolved T={cutoff_utc.isoformat()})",
        f"  label={csv_label} | n_bugfix_commits={csv_bugfixes} | prior_bugfixes={csv_prior}",
        f"Commits touching {normalized_file} in [{cutoff_utc.isoformat()}, {until_utc.isoformat()}]:",
    ]

    git_bugfixes = 0
    commit_count = 0
    for record in raw.split("\x1e"):
        # Use strip("\r\n") instead of strip() because Python treats \x1f (unit
        # separator) as whitespace and would strip an empty trailing body delimiter.
        record = record.strip("\r\n")
        if not record:
            continue
        parts = record.split("\x1f", 3)
        if len(parts) < 3:
            continue
        if len(parts) == 3:
            parts.append("")
        commit_hash, ts_raw, subject, body = parts
        commit_dt = parse_unix_utc(ts_raw)
        message = f"{subject}\n{body}".strip() if body.strip() else subject
        is_fix, reason = classify_message(message)
        if is_fix:
            git_bugfixes += 1
        commit_count += 1
        lines.append(
            f"  {commit_hash[:8]} | {commit_dt.date().isoformat()} | [{reason}] {subject}"
        )

    if commit_count == 0:
        lines.append("  (none)")

    passed = git_bugfixes == csv_bugfixes
    if passed:
        lines.append(
            f"PASS: git bug-fix count ({git_bugfixes}) matches CSV n_bugfix_commits ({csv_bugfixes})."
        )
    else:
        lines.append(
            f"FAIL: git bug-fix count ({git_bugfixes}) != CSV n_bugfix_commits ({csv_bugfixes})."
        )

    lines.append(
        "Note: the labeler skips commits touching more than 50 files and credits "
        "renames via PyDriller (plain git log without --follow does not replicate rename "
        "credit), so a FAIL should be inspected and is not automatically a bug."
    )
    return passed, "\n".join(lines)


def build_inspect_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for independent label inspection."""
    parser = argparse.ArgumentParser(
        prog="python -m backend.pipeline.dataset inspect",
        description="Inspect and cross-check CSV bug-fix labels against plain git log.",
    )
    parser.add_argument("repo_path", type=Path, help="Path to the local git repository.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to the dataset CSV.")
    parser.add_argument("--file", required=True, help="Repository-relative file path.")
    parser.add_argument(
        "--cutoff",
        required=True,
        help="Cutoff date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=90,
        help="Future label window in days (default: 90).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/features/cache"),
        help="Directory for per-cutoff CSV caches (default: data/features/cache).",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for sliding-window dataset generation."""
    parser = argparse.ArgumentParser(
        description=(
            "Build a time-window defect dataset across repository history "
            "(or use the 'inspect' subcommand to verify a single file's labels)."
        )
    )
    parser.add_argument(
        "repo_path",
        type=Path,
        help="Path to the local git repository.",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=180,
        help="History lookback window in days (default: 180).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=90,
        help="Future label window in days (default: 90).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=90,
        help="Step size between cutoffs in days (default: 90).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/features/cache"),
        help="Directory for per-cutoff CSV caches (default: data/features/cache).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output CSV path for the combined dataset.",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Use the legacy PyDriller + per-file git show pipeline.",
    )
    return parser


def compare_datasets(old_csv: Path, new_csv: Path) -> tuple[bool, str]:
    """Strictly compare two dataset CSVs on (cutoff, file_path) keys and all shared columns."""
    if not old_csv.is_file():
        raise FileNotFoundError(f"Old CSV does not exist: {old_csv}")
    if not new_csv.is_file():
        raise FileNotFoundError(f"New CSV does not exist: {new_csv}")

    old_df = pd.read_csv(old_csv)
    new_df = pd.read_csv(new_csv)

    old_keys = set(zip(old_df["cutoff"].astype(str), old_df["file_path"].astype(str)))
    new_keys = set(zip(new_df["cutoff"].astype(str), new_df["file_path"].astype(str)))

    missing_keys = sorted(old_keys - new_keys)
    extra_keys = sorted(new_keys - old_keys)

    lines: list[str] = [
        f"Comparing {old_csv} ({len(old_df)} rows) vs {new_csv} ({len(new_df)} rows)"
    ]
    has_diff = False

    if missing_keys:
        has_diff = True
        lines.append(f"Missing keys in new CSV ({len(missing_keys)}; showing up to 20):")
        for k in missing_keys[:20]:
            lines.append(f"  - {k}")
    if extra_keys:
        has_diff = True
        lines.append(f"Extra keys in new CSV ({len(extra_keys)}; showing up to 20):")
        for k in extra_keys[:20]:
            lines.append(f"  + {k}")

    common_keys = old_keys & new_keys
    if not common_keys:
        return False, "\n".join(lines + ["FAIL: No overlapping (cutoff, file_path) keys."])

    old_indexed = old_df.copy()
    new_indexed = new_df.copy()
    old_indexed["_key"] = list(zip(old_indexed["cutoff"].astype(str), old_indexed["file_path"].astype(str)))
    new_indexed["_key"] = list(zip(new_indexed["cutoff"].astype(str), new_indexed["file_path"].astype(str)))
    old_aligned = old_indexed[old_indexed["_key"].isin(common_keys)].sort_values("_key").reset_index(drop=True)
    new_aligned = new_indexed[new_indexed["_key"].isin(common_keys)].sort_values("_key").reset_index(drop=True)

    shared_cols = [c for c in old_df.columns if c in new_df.columns and c not in {"cutoff", "file_path"}]
    for col in shared_cols:
        s_old = old_aligned[col]
        s_new = new_aligned[col]
        if pd.api.types.is_float_dtype(s_old) or pd.api.types.is_float_dtype(s_new):
            a = pd.to_numeric(s_old, errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(s_new, errors="coerce").to_numpy(dtype=float)
            eq = np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
        else:
            eq = (s_old.fillna("__NA__").astype(str) == s_new.fillna("__NA__").astype(str)).to_numpy()

        mismatch_idx = np.flatnonzero(~eq)
        if len(mismatch_idx) > 0:
            has_diff = True
            lines.append(f"Column {col!r}: {len(mismatch_idx)} mismatch(es) (first 5):")
            for i in mismatch_idx[:5]:
                key = old_aligned.loc[int(i), "_key"]
                lines.append(
                    f"  {key} | old={s_old.iloc[int(i)]!r} vs new={s_new.iloc[int(i)]!r}"
                )

    if not has_diff:
        lines.append(
            f"PASS: All {len(common_keys)} (cutoff, file_path) rows and {len(shared_cols)} shared columns match."
        )
    else:
        lines.append("FAIL: Differences found.")
    return (not has_diff), "\n".join(lines)


def build_compare_parser() -> argparse.ArgumentParser:
    """Create CLI parser for comparing two dataset CSVs."""
    parser = argparse.ArgumentParser(
        prog="python -m backend.pipeline.dataset compare",
        description="Compare two dataset CSVs for strict equivalence.",
    )
    parser.add_argument("old_csv", type=Path, help="Reference dataset CSV.")
    parser.add_argument("new_csv", type=Path, help="Newly generated dataset CSV.")
    return parser


def clean_cache(
    repo_name: str,
    cache_dir: Path,
    delete: bool = False,
    extensions: tuple[str, ...] = (".py",),
) -> tuple[list[Path], int]:
    """List (and optionally delete) stale cutoff CSVs and commits/lizard caches for repo_name."""
    if not repo_name or "/" in repo_name or "\\" in repo_name or ".." in repo_name:
        raise ValueError(f"Invalid repository cache prefix: {repo_name!r}")

    if not cache_dir.is_dir():
        return [], 0

    current_suffix = f"__L{label_config_hash(extensions=extensions)}.csv"
    cutoff_prefix = f"{repo_name}__"
    commits_prefix = f"{repo_name}_commits_"
    lizard_prefix = f"{repo_name}_lizard_"

    stale_files = sorted(
        entry
        for entry in cache_dir.iterdir()
        if entry.is_file()
        and (
            (
                entry.suffix == ".csv"
                and entry.name.startswith(cutoff_prefix)
                and not entry.name.endswith(current_suffix)
            )
            or (
                entry.name.startswith(commits_prefix)
                and entry.suffix in {".csv", ".parquet"}
            )
            or (
                entry.name.startswith(lizard_prefix)
                and entry.suffix == ".sqlite"
            )
        )
    )
    total_bytes = sum(path.stat().st_size for path in stale_files)

    if delete:
        for path in stale_files:
            path.unlink()

    return stale_files, total_bytes


def build_clean_cache_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for pruning stale per-repo cache files."""
    parser = argparse.ArgumentParser(
        prog="python -m backend.pipeline.dataset clean-cache",
        description="List or delete stale cache files for one repository.",
    )
    parser.add_argument(
        "repo_name",
        help="Repository folder name prefix (e.g. psf__requests).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Actually delete stale cache files (default is dry-run).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/features/cache"),
        help="Cache directory path (default: data/features/cache).",
    )
    return parser


POOLED_REPOS: tuple[tuple[str, str], ...] = (
    ("requests", "psf__requests"),
    ("rich", "Textualize__rich"),
    ("flask", "pallets__flask"),
    ("click", "pallets__click"),
    ("jinja", "pallets__jinja"),
    ("httpx", "encode__httpx"),
    ("scrapy", "scrapy__scrapy"),
)


def top_bugfix_keywords(
    commits_df: pd.DataFrame,
    first_cutoff: datetime | None = None,
    last_cutoff: datetime | None = None,
    window_days: int = 90,
    top_k: int = 10,
) -> list[tuple[str, int]]:
    """Return top_k normalized BUG_PATTERN matches across deduplicated bug-fix commits."""
    if commits_df.empty:
        return []
    sub = commits_df[
        commits_df["is_bug_fix"].astype(bool) & (~commits_df["is_mass_commit"].astype(bool))
    ]
    if first_cutoff is not None and last_cutoff is not None:
        end_dt = _ensure_utc(last_cutoff) + timedelta(days=window_days)
        start_dt = _ensure_utc(first_cutoff)
        sub = sub[
            (sub["commit_date"] >= pd.Timestamp(start_dt))
            & (sub["commit_date"] < pd.Timestamp(end_dt))
        ]
    unique_commits = sub.drop_duplicates(subset=["commit_hash"])
    counts: Counter[str] = Counter()
    for row in unique_commits.itertuples(index=False):
        subj = row.message_subject if isinstance(row.message_subject, str) else ""
        body = row.message_body if isinstance(row.message_body, str) else ""
        msg = f"{subj}\n{body}".strip() if body else subj
        head = "\n".join(msg.splitlines()[:3])
        match = BUG_PATTERN.search(head)
        if match:
            token = re.sub(r"\s+#\d+", " #N", match.group(0).strip().lower())
            counts[token] += 1
    return counts.most_common(top_k)


def large_nloc_prefixes(
    df: pd.DataFrame,
    threshold: float = 0.20,
) -> list[tuple[str, float, int]]:
    """Return directory path prefixes holding > threshold of last-cutoff nloc."""
    if df.empty or "cutoff" not in df.columns or "nloc" not in df.columns:
        return []
    last_cutoff = sorted(df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))[-1]
    last_df = df[df["cutoff"].astype(str) == last_cutoff]
    total_nloc = float(last_df["nloc"].fillna(0).sum())
    if total_nloc <= 0.0:
        return []

    dir_totals: defaultdict[str, int] = defaultdict(int)
    for fp, nloc in zip(last_df["file_path"], last_df["nloc"].fillna(0)):
        parent = str(PurePosixPath(_normalize_repo_path(str(fp))).parent)
        prefix = "<root>" if parent == "." else parent
        dir_totals[prefix] += int(nloc)

    oversized = [
        (prefix, nloc_sum / total_nloc, nloc_sum)
        for prefix, nloc_sum in dir_totals.items()
        if (nloc_sum / total_nloc) > threshold
    ]
    oversized.sort(key=lambda item: (-item[1], item[0]))
    return oversized


def summarize_repo_diagnostics(
    repo_name: str,
    repo_path: Path,
    df: pd.DataFrame,
    commits_df: pd.DataFrame | None = None,
    cache_dir: Path | None = None,
    window_days: int = 90,
) -> dict[str, Any]:
    """Compute per-repo dataset size, positivity flags, top keywords, and large prefixes."""
    n_rows = int(len(df))
    n_cutoffs = int(df["cutoff"].nunique()) if not df.empty else 0
    n_positives = int(df["label"].sum()) if not df.empty else 0
    pos_rate = (n_positives / n_rows) if n_rows else 0.0

    flags: list[str] = []
    if pos_rate > 0.35:
        flags.append("HIGH_POS_RATE(>35%)")
    elif pos_rate < 0.03:
        flags.append("LOW_POS_RATE(<3%)")

    if commits_df is None:
        commits_df = build_commit_table(repo_path=repo_path, cache_dir=cache_dir)

    first_dt = pd.Timestamp(df["cutoff"].min()).to_pydatetime().replace(tzinfo=timezone.utc) if not df.empty else None
    last_dt = pd.Timestamp(df["cutoff"].max()).to_pydatetime().replace(tzinfo=timezone.utc) if not df.empty else None
    keywords = top_bugfix_keywords(
        commits_df,
        first_cutoff=first_dt,
        last_cutoff=last_dt,
        window_days=window_days,
        top_k=10,
    )
    large_groups = large_nloc_prefixes(df, threshold=0.20)
    return {
        "repo": repo_name,
        "rows": n_rows,
        "cutoffs": n_cutoffs,
        "positives": n_positives,
        "positive_rate": pos_rate,
        "flags": flags,
        "top_keywords": keywords,
        "large_prefixes": large_groups,
    }


def format_repo_diagnostics(diag: dict[str, Any], elapsed_s: float | None = None) -> str:
    """Format single-repo summary diagnostics for terminal inspection."""
    flag_str = ", ".join(diag["flags"]) if diag["flags"] else "OK"
    timing_str = f" | time={elapsed_s:.2f}s" if elapsed_s is not None else ""
    kw_str = ", ".join(f"{kw}({cnt})" for kw, cnt in diag["top_keywords"]) or "(none)"
    prefix_str = (
        ", ".join(f"{pref} ({share:.1%}, {nloc} nloc)" for pref, share, nloc in diag["large_prefixes"])
        or "(none)"
    )
    return "\n".join(
        [
            f"[{diag['repo']}] rows={diag['rows']} | cutoffs={diag['cutoffs']} | "
            f"positives={diag['positives']} ({diag['positive_rate']:.2%}) | flag={flag_str}{timing_str}",
            f"  Top 10 bug-fix keywords: {kw_str}",
            f"  Prefixes >20% last-cutoff nloc: {prefix_str}",
        ]
    )


def build_pooled_dataset(
    repos: Sequence[tuple[str, str]] = POOLED_REPOS,
    repos_dir: Path = Path("data/repos"),
    out_dir: Path = Path("data/features"),
    cache_dir: Path = Path("data/features/cache"),
    lookback_days: int = 180,
    window_days: int = 90,
    step_days: int = 90,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build all repo datasets, run diagnostics, and write out_dir/pooled_dataset.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pooled_frames: list[pd.DataFrame] = []
    diagnostics: list[dict[str, Any]] = []

    for repo_short, folder_name in repos:
        repo_path = repos_dir / folder_name
        if not repo_path.is_dir():
            raise FileNotFoundError(f"Repository directory does not exist: {repo_path}")

        start_t = time.monotonic()
        first_date, last_date = get_commit_date_range(repo_path)
        cutoffs = make_cutoffs(
            first_date=first_date,
            last_date=last_date,
            lookback_days=lookback_days,
            window_days=window_days,
            step_days=step_days,
        )
        df = build_dataset(
            repo_path=repo_path,
            cutoffs=cutoffs,
            lookback_days=lookback_days,
            window_days=window_days,
            cache_dir=cache_dir,
        )
        elapsed_s = time.monotonic() - start_t
        per_repo_csv = out_dir / f"{repo_short}_dataset.csv"
        df.to_csv(per_repo_csv, index=False)

        diag = summarize_repo_diagnostics(
            repo_name=repo_short,
            repo_path=repo_path,
            df=df,
            cache_dir=cache_dir,
            window_days=window_days,
        )
        diag["elapsed_s"] = elapsed_s
        diagnostics.append(diag)
        print(format_repo_diagnostics(diag, elapsed_s=elapsed_s))

        tagged = df.copy()
        tagged.insert(0, "repo", repo_short)
        pooled_frames.append(tagged)

    pooled_df = pd.concat(pooled_frames, ignore_index=True)
    pooled_csv = out_dir / "pooled_dataset.csv"
    pooled_df.to_csv(pooled_csv, index=False)
    total_pos = int(pooled_df["label"].sum())
    print(
        f"\nWrote pooled dataset: {len(pooled_df)} rows across {len(repos)} repos "
        f"({total_pos} positives, {total_pos / max(len(pooled_df), 1):.2%}) -> {pooled_csv}"
    )

    try:
        from backend.ml.report_schema import build_standard_report_payload, write_standard_report_json
        from backend.ml.train import _get_git_commit_hash

        elapsed_vals = [float(d["elapsed_s"]) for d in diagnostics]
        per_repo_timing = {
            str(d["repo"]): {
                "rows": int(d["rows"]),
                "cutoffs": int(d["cutoffs"]),
                "positives": int(d["positives"]),
                "positive_rate": float(d["positive_rate"]),
                "elapsed_s": round(float(d["elapsed_s"]), 3),
            }
            for d in diagnostics
        }
        repos_payload = [
            {
                "name": str(d["repo"]),
                "cutoffs": int(d["cutoffs"]),
                "test_cutoffs": int(d["cutoffs"]),
                "valid_cutoffs": int(d["cutoffs"]),
                "positives": int(d["positives"]),
                "status": "ok" if not d["flags"] else ",".join(d["flags"]),
            }
            for d in diagnostics
        ]
        mining_json_path = Path("docs/results/mining.json")
        if out_dir != Path("data/features"):
            mining_json_path = out_dir / "mining.json"
        mining_payload = build_standard_report_payload(
            report_name="mining",
            git_commit=_get_git_commit_hash(Path.cwd()),
            repos=repos_payload,
            metrics={
                "per_repo": per_repo_timing,
                "max_elapsed_s": round(max(elapsed_vals), 3) if elapsed_vals else 0.0,
                "mean_elapsed_s": round(sum(elapsed_vals) / len(elapsed_vals), 3) if elapsed_vals else 0.0,
                "total_elapsed_s": round(sum(elapsed_vals), 3),
                "total_rows": int(len(pooled_df)),
            },
            comparisons=[],
            sanity={"null_check": {}, "split_integrity": {}},
        )
        write_standard_report_json(mining_json_path, mining_payload)
    except Exception as exc:
        logger.warning("Could not write mining results JSON: %s", exc)

    return pooled_df, diagnostics


def build_pool_parser() -> argparse.ArgumentParser:
    """Create CLI parser for building and diagnosing the multi-repo pooled dataset."""
    parser = argparse.ArgumentParser(
        prog="python -m backend.pipeline.dataset pool",
        description="Build all 7 repository datasets, print diagnostics, and write pooled_dataset.csv.",
    )
    parser.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/features/cache"))
    parser.add_argument("--lookback", type=int, default=180)
    parser.add_argument("--window", type=int, default=90)
    parser.add_argument("--step", type=int, default=90)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run dataset generation, inspect, or clean-cache from the CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raw_argv = sys.argv[1:] if argv is None else list(argv)

    if raw_argv and raw_argv[0] == "inspect":
        inspect_args = build_inspect_parser().parse_args(raw_argv[1:])
        passed, report = inspect_file_labels(
            repo_path=inspect_args.repo_path,
            csv_path=inspect_args.csv,
            file_path=inspect_args.file,
            cutoff_date=inspect_args.cutoff,
            window_days=inspect_args.window,
            cache_dir=inspect_args.cache_dir,
        )
        print(report)
        return 0 if passed else 1

    if raw_argv and raw_argv[0] == "compare":
        cmp_args = build_compare_parser().parse_args(raw_argv[1:])
        ok, report = compare_datasets(cmp_args.old_csv, cmp_args.new_csv)
        print(report)
        return 0 if ok else 1

    if raw_argv and raw_argv[0] == "clean-cache":
        clean_args = build_clean_cache_parser().parse_args(raw_argv[1:])
        stale_files, total_bytes = clean_cache(
            repo_name=clean_args.repo_name,
            cache_dir=clean_args.cache_dir,
            delete=clean_args.yes,
        )
        for path in stale_files:
            print(f"  {path.name}")
        action = "Deleted" if clean_args.yes else "Found"
        print(
            f"{action} {len(stale_files)} stale cache file(s) for "
            f"{clean_args.repo_name} ({total_bytes} bytes)."
        )
        if stale_files and not clean_args.yes:
            print("Re-run with --yes to delete them.")
        return 0

    if raw_argv and raw_argv[0] == "pool":
        pool_args = build_pool_parser().parse_args(raw_argv[1:])
        build_pooled_dataset(
            repos_dir=pool_args.repos_dir,
            out_dir=pool_args.out_dir,
            cache_dir=pool_args.cache_dir,
            lookback_days=pool_args.lookback,
            window_days=pool_args.window,
            step_days=pool_args.step,
        )
        return 0

    args = build_parser().parse_args(raw_argv)

    if not args.repo_path.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {args.repo_path}")

    first_date, last_date = get_commit_date_range(args.repo_path)
    cutoffs = make_cutoffs(
        first_date=first_date,
        last_date=last_date,
        lookback_days=args.lookback,
        window_days=args.window,
        step_days=args.step,
    )
    if not cutoffs:
        raise RuntimeError(
            f"No valid cutoffs fit between {first_date.date()} and {last_date.date()} "
            f"with lookback={args.lookback} and window={args.window}"
        )

    builder = build_dataset_legacy if args.legacy else build_dataset
    dataset = builder(
        repo_path=args.repo_path,
        cutoffs=cutoffs,
        lookback_days=args.lookback,
        window_days=args.window,
        cache_dir=args.cache_dir,
    )
    log_dataset_summary(dataset)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.out, index=False)
    print(
        f"Wrote {len(dataset)} rows across {len(cutoffs)} cutoffs to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
