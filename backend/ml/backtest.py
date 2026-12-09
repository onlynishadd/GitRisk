from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import logging
import math
from pathlib import Path, PurePosixPath
import subprocess
from typing import Any, Sequence

import numpy as np
import pandas as pd

from backend.ml.evaluate import drop_generated, evaluate_scores
from backend.ml.pooled import _fast_pr_auc, _fast_roc_auc_batch
from backend.ml.report_schema import (
    build_standard_report_payload,
    direction_label,
    write_standard_report_json,
)
from backend.ml.train import (
    _clean_json_value,
    _get_git_commit_hash,
    fit_xgb,
    resolve_active_features,
)
from backend.pipeline import features as features_module
from backend.pipeline.dataset import POOLED_REPOS
from backend.pipeline.features import (
    MAX_FILES_PER_COMMIT,
    _is_included_source_file,
    _normalize_repo_path,
)
from backend.pipeline.mine import build_commit_table, extract_complexity_cached
from backend.pipeline.pr_risk import (
    ChangedFile,
    TouchedFunction,
    classify_pr,
    is_test_file,
    score_changed_files,
)

logger = logging.getLogger(__name__)

MAX_EVAL_COMMITS_PER_REPO: int = 400
OUTCOME_WINDOW_DAYS: int = 90
LOOKBACK_DAYS: int = 180
AUTHOR_RECENT_DAYS: int = 90
BLOCK_DAYS: int = 30
MIN_WALKFORWARD_TRAIN_CUTOFFS: int = 8

MIN_REPO_COMMITS: int = 150
MIN_REPO_POSITIVES: int = 30
N_BOOTSTRAPS: int = 2000
BOOT_SEED: int = 0
SAMPLE_SEED: int = 42

JIT_FEATURES: list[str] = [
    "lines_added",
    "lines_deleted",
    "n_files",
    "n_dirs",
    "dir_entropy",
    "max_file_nloc",
    "max_file_ccn",
    "author_prior_commits",
    "author_commits_90d",
    "days_since_author_last_commit",
    "touched_files_prior_bugfixes",
    "file_model_max",
    "file_model_mean",
    "hour_of_day_utc",
    "is_bug_fix_commit",
]

SCORER_NAMES: tuple[str, ...] = (
    "size_baseline",
    "files_baseline",
    "file_model_max",
    "file_model_mean",
    "phase8",
    "jit",
)

MODEL_BASED_SCORERS: tuple[str, ...] = (
    "file_model_max",
    "file_model_mean",
    "phase8",
    "jit",
)

V2_BASELINES: tuple[str, ...] = (
    "size_baseline",
    "files_baseline",
    "max_file_nloc",
    "max_file_ccn",
    "touched_files_prior_bugfixes",
    "author_experience",
    "churn_touched_files_90d",
)

V2_SCORER_NAMES: tuple[str, ...] = (
    *V2_BASELINES,
    *MODEL_BASED_SCORERS,
)


def compute_touched_files_churn_90d_map(
    commits_df: pd.DataFrame,
    window_days: int = AUTHOR_RECENT_DAYS,
) -> dict[str, int]:
    """Compute pre-commit 90-day churn over touched Python files for every non-mass commit."""
    if commits_df.empty:
        return {}

    work = commits_df.copy()
    work["commit_date"] = pd.to_datetime(work["commit_date"], utc=True)

    commit_records: list[dict[str, Any]] = []
    for c_hash, grp in work.groupby("commit_hash", sort=False):
        first_row = grp.iloc[0]
        if bool(first_row["is_mass_commit"]):
            continue
        c_dt = first_row["commit_date"].to_pydatetime()
        src_entries: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        for row in grp.itertuples(index=False):
            fp = _normalize_repo_path(str(row.file_path)) if isinstance(row.file_path, str) else ""
            old_p = _normalize_repo_path(str(row.old_path)) if isinstance(row.old_path, str) and row.old_path else None
            if not fp or not _is_included_source_file(fp, (".py",)):
                continue
            if fp in seen_paths:
                continue
            seen_paths.add(fp)
            src_entries.append(
                {
                    "file_path": fp,
                    "old_path": old_p,
                    "churn": int(row.added) + int(row.deleted),
                }
            )
        if src_entries:
            commit_records.append(
                {
                    "commit_hash": str(c_hash),
                    "commit_date": c_dt,
                    "entries": src_entries,
                }
            )

    commit_records.sort(key=lambda r: (r["commit_date"], r["commit_hash"]))
    file_churn_history: dict[str, deque[tuple[datetime, int]]] = defaultdict(deque)
    out: dict[str, int] = {}

    idx = 0
    n_rec = len(commit_records)
    while idx < n_rec:
        batch_dt = commit_records[idx]["commit_date"]
        batch: list[dict[str, Any]] = []
        while idx < n_rec and commit_records[idx]["commit_date"] == batch_dt:
            batch.append(commit_records[idx])
            idx += 1

        cutoff_90d = batch_dt - timedelta(days=window_days)
        for rec in batch:
            total_churn = 0
            for entry in rec["entries"]:
                fp = entry["file_path"]
                old_p = entry["old_path"]
                lookup_hist_path = old_p if old_p else fp
                for cand_p in ({fp, lookup_hist_path}):
                    fdq = file_churn_history.get(cand_p)
                    if fdq:
                        while fdq and fdq[0][0] < cutoff_90d:
                            fdq.popleft()
                target_hist = file_churn_history.get(lookup_hist_path) or file_churn_history.get(fp)
                if target_hist:
                    total_churn += sum(ch for _, ch in target_hist)
            out[rec["commit_hash"]] = int(total_churn)

        for rec in batch:
            c_dt = rec["commit_date"]
            for entry in rec["entries"]:
                fp = entry["file_path"]
                old_p = entry["old_path"]
                if old_p and old_p in file_churn_history and fp not in file_churn_history:
                    file_churn_history[fp] = deque(file_churn_history[old_p])
                file_churn_history[fp].append((c_dt, int(entry["churn"])))

    return out


def _dir_entropy(file_paths: Sequence[str]) -> float:
    """Compute Shannon entropy (base 2) over touched parent directories."""
    if len(file_paths) <= 1:
        return 0.0
    counts = Counter(PurePosixPath(fp).parent.as_posix() for fp in file_paths)
    total = len(file_paths)
    entropy = 0.0
    for count in counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return float(entropy)


def _batch_parent_complexity(
    repo_path: Path,
    commit_lookup_pairs: list[tuple[str, str]],
    lizard_db_path: Path | None,
) -> dict[tuple[str, str], tuple[float, float]]:
    """Resolve parent-commit blob SHAs in bulk and load/compute Lizard (nloc, max_ccn)."""
    if not commit_lookup_pairs:
        return {}

    unique_pairs = sorted(set(commit_lookup_pairs))
    queries = "".join(f"{sha}^:{fp}\n" for sha, fp in unique_pairs).encode("utf-8")

    try:
        proc = subprocess.run(
            ["git", "cat-file", "--batch-check=%(objecttype) %(objectname)"],
            cwd=repo_path,
            input=queries,
            capture_output=True,
            shell=False,
        )
    except OSError as exc:
        raise RuntimeError(f"git cat-file --batch-check failed in {repo_path}: {exc}") from exc

    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git cat-file --batch-check failed: {stderr}")

    lines = proc.stdout.decode("utf-8", errors="replace").splitlines()
    blob_requests: list[tuple[str, str]] = []
    pair_to_blob: dict[tuple[str, str], tuple[str, str]] = {}

    for (sha, fp), raw_line in zip(unique_pairs, lines):
        parts = raw_line.strip().split()
        if len(parts) >= 2 and parts[0] == "blob":
            blob_sha = parts[1]
            req_key = f"{sha[:12]}::{fp}"
            pair_to_blob[(sha, fp)] = (req_key, blob_sha)
            blob_requests.append((req_key, blob_sha))

    if not blob_requests:
        return {}

    comp_df, _, _ = extract_complexity_cached(
        repo_path=repo_path,
        file_blobs=blob_requests,
        db_path=lizard_db_path,
        max_workers=1,
    )
    comp_by_key: dict[str, tuple[float, float]] = {}
    for _, row in comp_df.iterrows():
        nloc = float(row["nloc"]) if pd.notna(row["nloc"]) else 0.0
        max_ccn = float(row["max_ccn"]) if pd.notna(row["max_ccn"]) else float("nan")
        comp_by_key[str(row["file_path"])] = (nloc, max_ccn)

    out: dict[tuple[str, str], tuple[float, float]] = {}
    for pair, (req_key, _) in pair_to_blob.items():
        if req_key in comp_by_key:
            out[pair] = comp_by_key[req_key]
    return out


def compute_commit_outcome(
    commit_hash: str,
    commit_dt: datetime,
    touched_paths: Sequence[str],
    bugfix_events_by_file: dict[str, list[tuple[datetime, str]]],
    window_days: int = OUTCOME_WINDOW_DAYS,
) -> int:
    """Return 1 iff a later broad bug-fix commit touches a same file within (0, window_days]."""
    end_dt = commit_dt + timedelta(days=window_days)
    for fp in touched_paths:
        events = bugfix_events_by_file.get(fp)
        if not events:
            continue
        # bisect_right on (commit_dt, "\uffff") ensures timestamps == commit_dt are skipped
        # only if equal; better yet, iterate from bisect_left on commit_dt and guard strictly > commit_dt.
        idx = bisect_left(events, (commit_dt, ""))
        while idx < len(events):
            ev_dt, ev_hash = events[idx]
            if ev_dt > end_dt:
                break
            if ev_dt > commit_dt and ev_hash != commit_hash:
                return 1
            idx += 1
    return 0


def _train_walkforward_file_models(
    dataset_df: pd.DataFrame,
    min_train_cutoffs: int = MIN_WALKFORWARD_TRAIN_CUTOFFS,
    window_days: int = OUTCOME_WINDOW_DAYS,
) -> list[dict[str, Any]]:
    """Fit purged walk-forward xgboost_small (no file_age_days) file models for each cutoff."""
    df = drop_generated(dataset_df).copy()
    if df.empty:
        return []
    active_features = resolve_active_features("file_age_days")
    unique_cutoffs = sorted(df["cutoff"].astype(str).unique(), key=lambda c: pd.Timestamp(c))
    if len(unique_cutoffs) <= min_train_cutoffs:
        return []

    snapshots: list[dict[str, Any]] = []
    for idx in range(min_train_cutoffs, len(unique_cutoffs)):
        cutoff_str = unique_cutoffs[idx]
        cutoff_dt = pd.Timestamp(cutoff_str).tz_localize("UTC") if pd.Timestamp(cutoff_str).tzinfo is None else pd.Timestamp(cutoff_str).tz_convert("UTC")
        purge_limit = pd.Timestamp(cutoff_str) - pd.Timedelta(days=window_days)
        train_cuts = [c for c in unique_cutoffs[:idx] if pd.Timestamp(c) <= purge_limit]
        if not train_cuts:
            continue

        train_df = df[df["cutoff"].astype(str).isin(train_cuts)]
        if train_df["label"].nunique() < 2:
            continue

        base_df = df[df["cutoff"].astype(str) == cutoff_str].copy().reset_index(drop=True)
        if base_df.empty:
            continue

        model = fit_xgb(train_df, variant="xgboost_small", feature_names=active_features)
        probs = model.predict_proba(base_df[active_features])[:, 1]
        file_scores = {
            str(fp): float(prob)
            for fp, prob in zip(base_df["file_path"], probs)
        }
        snapshots.append(
            {
                "cutoff": cutoff_str,
                "cutoff_dt": cutoff_dt.to_pydatetime(),
                "train_max_cutoff": train_cuts[-1],
                "model": model,
                "active_features": active_features,
                "base_df": base_df,
                "file_scores": file_scores,
                "ref_scores": np.asarray(probs, dtype=float),
            }
        )
    return snapshots


def _stratified_monthly_sample(
    df: pd.DataFrame,
    max_rows: int = MAX_EVAL_COMMITS_PER_REPO,
    seed: int = SAMPLE_SEED,
) -> pd.DataFrame:
    """Sample up to max_rows commits stratified by calendar month with a deterministic seed."""
    if len(df) <= max_rows or df.empty:
        return df.copy()

    work = df.copy()
    months = pd.to_datetime(work["commit_date"], utc=True).dt.strftime("%Y-%m")
    work["_month"] = months
    month_counts = work["_month"].value_counts().sort_index()
    total = len(work)

    # Proportional allocation across calendar months with largest-remainder rounding.
    raw_alloc = {m: (cnt / total) * max_rows for m, cnt in month_counts.items()}
    alloc = {m: min(int(month_counts[m]), int(math.floor(val))) for m, val in raw_alloc.items()}
    remaining = max_rows - sum(alloc.values())
    remainders = sorted(
        month_counts.index,
        key=lambda m: (-(raw_alloc[m] - alloc[m]), m),
    )
    for m in remainders:
        if remaining <= 0:
            break
        if alloc[m] < int(month_counts[m]):
            alloc[m] += 1
            remaining -= 1

    rng = np.random.default_rng(seed)
    chosen_indices: list[int] = []
    for m in sorted(month_counts.index):
        take = alloc[m]
        if take <= 0:
            continue
        idxs = work.index[work["_month"] == m].to_numpy()
        if take >= len(idxs):
            chosen_indices.extend(idxs.tolist())
        else:
            picked = rng.choice(idxs, size=take, replace=False)
            chosen_indices.extend(picked.tolist())

    sampled = work.loc[chosen_indices].drop(columns=["_month"])
    return sampled.sort_values("commit_date").reset_index(drop=True)


def _score_phase8_for_commit(
    row: pd.Series,
    touched_files: list[dict[str, Any]],
    tests_changed: bool,
    snapshot: dict[str, Any],
) -> tuple[float, str, int]:
    """Run shipped Phase 8 score_changed_files + classify_pr on one historical commit."""
    changed_objs: list[ChangedFile] = []
    scoring_rows: list[dict[str, Any]] = []
    new_paths: set[str] = set()
    functions_by_path: dict[str, list[TouchedFunction]] = {}

    base_df: pd.DataFrame = snapshot["base_df"]
    active_features: list[str] = snapshot["active_features"]
    base_by_path: dict[str, dict[str, Any]] = {
        str(r["file_path"]): r.to_dict() for _, r in base_df.iterrows()
    }

    for f_info in touched_files:
        fp = f_info["file_path"]
        old_fp = f_info.get("old_path")
        added = int(f_info["added"])
        deleted = int(f_info["deleted"])
        changed_objs.append(
            ChangedFile(
                path=fp,
                old_path=old_fp,
                added_lines=added,
                deleted_lines=deleted,
                changed_ranges=[],
                is_test=False,
            )
        )
        base_row = base_by_path.get(fp)
        if base_row is None and old_fp:
            base_row = base_by_path.get(old_fp)

        if base_row is not None:
            r_copy = dict(base_row)
            r_copy["file_path"] = fp
            scoring_rows.append(r_copy)
        else:
            new_paths.add(fp)
            r_new = {col: 0.0 for col in base_df.columns}
            r_new["file_path"] = fp
            if "days_since_last_change" in r_new:
                r_new["days_since_last_change"] = float(LOOKBACK_DAYS)
            if "days_since_last_bugfix" in r_new:
                r_new["days_since_last_bugfix"] = float(LOOKBACK_DAYS)
            if "nloc" in r_new:
                r_new["nloc"] = float(f_info["nloc"])
            if "max_ccn" in r_new:
                r_new["max_ccn"] = float(f_info["max_ccn"])
            scoring_rows.append(r_new)

        ccn_val = f_info["max_ccn"]
        int_ccn = int(round(ccn_val)) if (ccn_val is not None and not math.isnan(float(ccn_val))) else 0
        if int_ccn > 0:
            functions_by_path[fp] = [
                TouchedFunction(name="<file_max>", start_line=1, end_line=1, ccn=int_ccn, flags=[])
            ]
        else:
            functions_by_path[fp] = []

    if not changed_objs or not scoring_rows:
        return 0.0, "Low", 0

    scoring_df = pd.DataFrame(scoring_rows)
    for col in active_features:
        if col in scoring_df.columns:
            scoring_df[col] = pd.to_numeric(scoring_df[col], errors="coerce").astype(float)

    scored_files = score_changed_files(
        changed=changed_objs,
        model=snapshot["model"],
        feature_names=active_features,
        scoring_df=scoring_df,
        reference_df=base_df,
        reference_scores=snapshot["ref_scores"],
        functions_by_path=functions_by_path,
        new_file_paths=new_paths,
    )
    total_lines = int(row["lines_added"] + row["lines_deleted"])
    level, needs_extra_testing, _ = classify_pr(
        scored_files,
        total_lines_changed=total_lines,
        tests_changed=tests_changed,
    )
    base_rank = {"Low": 0.0, "Medium": 1.0, "High": 2.0}[level]
    numeric_score = base_rank + (0.5 if needs_extra_testing else 0.0)
    return float(numeric_score), level, int(needs_extra_testing)


def build_commit_eval_data(
    repo_name: str,
    repo_path: Path,
    commits_df: pd.DataFrame,
    dataset_df: pd.DataFrame,
    lizard_db_path: Path | None = None,
    max_eval_commits: int = MAX_EVAL_COMMITS_PER_REPO,
    window_days: int = OUTCOME_WINDOW_DAYS,
    lookback_days: int = LOOKBACK_DAYS,
    min_train_cutoffs: int = MIN_WALKFORWARD_TRAIN_CUTOFFS,
    seed: int = SAMPLE_SEED,
    include_phase8: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Build observable commit features + outcomes for JIT training and stratified eval sample."""
    snapshots = _train_walkforward_file_models(
        dataset_df=dataset_df,
        min_train_cutoffs=min_train_cutoffs,
        window_days=window_days,
    )
    if not snapshots or commits_df.empty:
        return pd.DataFrame(), pd.DataFrame(), snapshots

    snapshot_dates = [s["cutoff_dt"] for s in snapshots]
    wf_start_dt = snapshot_dates[0]
    last_repo_dt = pd.to_datetime(commits_df["commit_date"], utc=True).max().to_pydatetime()
    obs_end_dt = last_repo_dt - timedelta(days=window_days)

    work = commits_df.copy()
    work["commit_date"] = pd.to_datetime(work["commit_date"], utc=True)

    # Sort commits chronologically without reordering within the same commit.
    commit_records: list[dict[str, Any]] = []
    bugfix_events_by_file: dict[str, list[tuple[datetime, str]]] = defaultdict(list)

    for c_hash, grp in work.groupby("commit_hash", sort=False):
        first_row = grp.iloc[0]
        c_dt = first_row["commit_date"].to_pydatetime()
        is_mass = bool(first_row["is_mass_commit"])
        is_bf = bool(first_row["is_bug_fix"])
        author_id = str(first_row["author_email"] or first_row["author"] or "").strip()

        src_entries: list[dict[str, Any]] = []
        tests_changed = False
        seen_paths: set[str] = set()

        for row in grp.itertuples(index=False):
            fp = _normalize_repo_path(str(row.file_path)) if isinstance(row.file_path, str) else ""
            old_p = _normalize_repo_path(str(row.old_path)) if isinstance(row.old_path, str) and row.old_path else None
            if fp and is_test_file(fp):
                tests_changed = True
            if not fp or not _is_included_source_file(fp, (".py",)):
                continue
            if fp in seen_paths:
                continue
            seen_paths.add(fp)
            src_entries.append(
                {
                    "file_path": fp,
                    "old_path": old_p,
                    "added": int(row.added),
                    "deleted": int(row.deleted),
                }
            )
            if not is_mass and is_bf:
                bugfix_events_by_file[fp].append((c_dt, str(c_hash)))
                if old_p and _is_included_source_file(old_p, (".py",)):
                    bugfix_events_by_file[old_p].append((c_dt, str(c_hash)))

        if is_mass or not src_entries:
            continue

        commit_records.append(
            {
                "commit_hash": str(c_hash),
                "commit_date": c_dt,
                "author_id": author_id,
                "is_bug_fix": is_bf,
                "tests_changed": tests_changed,
                "entries": src_entries,
            }
        )

    for ev_list in bugfix_events_by_file.values():
        ev_list.sort(key=lambda item: (item[0], item[1]))

    commit_records.sort(key=lambda r: (r["commit_date"], r["commit_hash"]))
    observable_records = [r for r in commit_records if r["commit_date"] <= obs_end_dt]
    if not observable_records:
        return pd.DataFrame(), pd.DataFrame(), snapshots

    # Pre-fetch parent blob complexity for all observable non-mass Python files in one batch.
    parent_queries: list[tuple[str, str]] = [
        (rec["commit_hash"], entry["old_path"] or entry["file_path"])
        for rec in observable_records
        for entry in rec["entries"]
    ]
    parent_comp = _batch_parent_complexity(repo_path, parent_queries, lizard_db_path=lizard_db_path)

    # Sweep strictly in timestamp batches so same-second commits never leak into each other.
    author_history: dict[str, deque[datetime]] = defaultdict(deque)
    author_total_count: Counter[str] = Counter()
    file_bugfix_history: dict[str, deque[datetime]] = defaultdict(deque)
    file_churn_history: dict[str, deque[tuple[datetime, int]]] = defaultdict(deque)

    all_rows: list[dict[str, Any]] = []
    touched_by_hash: dict[str, list[dict[str, Any]]] = {}

    idx = 0
    n_rec = len(commit_records)
    while idx < n_rec:
        batch_dt = commit_records[idx]["commit_date"]
        batch: list[dict[str, Any]] = []
        while idx < n_rec and commit_records[idx]["commit_date"] == batch_dt:
            batch.append(commit_records[idx])
            idx += 1

        lookback_cutoff = batch_dt - timedelta(days=lookback_days)
        author_90d_cutoff = batch_dt - timedelta(days=AUTHOR_RECENT_DAYS)

        for rec in batch:
            c_dt = rec["commit_date"]
            if c_dt <= obs_end_dt:
                c_hash = rec["commit_hash"]
                entries = rec["entries"]
                author_id = rec["author_id"]

                # Author history strictly before c_dt.
                a_total = int(author_total_count.get(author_id, 0)) if author_id else 0
                a_recent = 0
                days_last_author = 180.0
                if author_id and author_id in author_history and author_history[author_id]:
                    dq = author_history[author_id]
                    while dq and dq[0] < author_90d_cutoff:
                        dq.popleft()
                    a_recent = len(dq)
                    if dq:
                        days_last_author = max(0.0, (c_dt - dq[-1]).total_seconds() / 86400.0)
                    elif a_total > 0:
                        # No commit in recent 90d window; check total count only if non-empty.
                        days_last_author = 180.0

                # Prior bugfixes over touched files strictly in [c_dt - 180d, c_dt)
                # and pre-commit 90d churn strictly in [c_dt - 90d, c_dt).
                prior_bf_sum = 0
                touched_churn_90d = 0
                parent_nlocs: list[float] = []
                parent_ccns: list[float] = []
                enriched_entries: list[dict[str, Any]] = []
                paths: list[str] = []

                for entry in entries:
                    fp = entry["file_path"]
                    old_p = entry["old_path"]
                    paths.append(fp)
                    lookup_hist_path = old_p if old_p else fp
                    for cand_p in ({fp, lookup_hist_path}):
                        fdq = file_bugfix_history.get(cand_p)
                        if fdq:
                            while fdq and fdq[0] < lookback_cutoff:
                                fdq.popleft()
                        cdq = file_churn_history.get(cand_p)
                        if cdq:
                            while cdq and cdq[0][0] < author_90d_cutoff:
                                cdq.popleft()
                    # Prefer old_path history if file was just renamed, else current path.
                    target_hist = file_bugfix_history.get(lookup_hist_path) or file_bugfix_history.get(fp)
                    if target_hist:
                        prior_bf_sum += len(target_hist)
                    target_churn = file_churn_history.get(lookup_hist_path) or file_churn_history.get(fp)
                    if target_churn:
                        touched_churn_90d += sum(ch for _, ch in target_churn)

                    lookup_blob = (c_hash, old_p or fp)
                    nloc_v, ccn_v = parent_comp.get(lookup_blob, (0.0, float("nan")))
                    parent_nlocs.append(nloc_v)
                    if not math.isnan(ccn_v):
                        parent_ccns.append(ccn_v)
                    enriched_entries.append({**entry, "nloc": nloc_v, "max_ccn": ccn_v})

                touched_by_hash[c_hash] = enriched_entries

                lines_added = sum(e["added"] for e in entries)
                lines_deleted = sum(e["deleted"] for e in entries)
                n_files = len(entries)
                n_dirs = len({PurePosixPath(p).parent.as_posix() for p in paths})
                dir_ent = _dir_entropy(paths)
                max_nloc = max(parent_nlocs) if parent_nlocs else 0.0
                max_ccn = max(parent_ccns) if parent_ccns else float("nan")

                # Latest walk-forward snapshot <= commit_date (strict causal model assignment).
                snap_idx = bisect_right(snapshot_dates, c_dt) - 1
                model_cutoff = ""
                train_max_cutoff = ""
                file_scores_list: list[float] = []
                if snap_idx >= 0:
                    snap = snapshots[snap_idx]
                    model_cutoff = snap["cutoff"]
                    train_max_cutoff = snap["train_max_cutoff"]
                    f_map = snap["file_scores"]
                    for entry in entries:
                        sc = f_map.get(entry["file_path"])
                        if sc is None and entry["old_path"]:
                            sc = f_map.get(entry["old_path"])
                        file_scores_list.append(float(sc) if sc is not None else 0.0)
                    file_model_max = max(file_scores_list) if file_scores_list else 0.0
                    file_model_mean = float(np.mean(file_scores_list)) if file_scores_list else 0.0
                else:
                    file_model_max = 0.0
                    file_model_mean = 0.0

                y = compute_commit_outcome(
                    commit_hash=c_hash,
                    commit_dt=c_dt,
                    touched_paths=paths,
                    bugfix_events_by_file=bugfix_events_by_file,
                    window_days=window_days,
                )

                all_rows.append(
                    {
                        "repo": repo_name,
                        "commit_hash": c_hash,
                        "commit_date": c_dt.isoformat(),
                        "in_walkforward": int(c_dt >= wf_start_dt and snap_idx >= 0),
                        "model_cutoff": model_cutoff,
                        "train_max_cutoff": train_max_cutoff,
                        "tests_changed": int(rec["tests_changed"]),
                        "lines_added": int(lines_added),
                        "lines_deleted": int(lines_deleted),
                        "n_files": int(n_files),
                        "n_dirs": int(n_dirs),
                        "dir_entropy": float(dir_ent),
                        "max_file_nloc": float(max_nloc),
                        "max_file_ccn": float(max_ccn),
                        "author_prior_commits": int(a_total),
                        "author_commits_90d": int(a_recent),
                        "days_since_author_last_commit": float(days_last_author),
                        "touched_files_prior_bugfixes": int(prior_bf_sum),
                        "churn_touched_files_90d": int(touched_churn_90d),
                        "file_model_max": float(file_model_max),
                        "file_model_mean": float(file_model_mean),
                        "hour_of_day_utc": int(c_dt.astimezone(timezone.utc).hour),
                        "is_bug_fix_commit": int(rec["is_bug_fix"]),
                        "y": int(y),
                    }
                )

        # Flush current timestamp batch into history state ONLY after all commits in batch were scored.
        for rec in batch:
            c_dt = rec["commit_date"]
            author_id = rec["author_id"]
            if author_id:
                author_total_count[author_id] += 1
                author_history[author_id].append(c_dt)
            for entry in rec["entries"]:
                fp = entry["file_path"]
                old_p = entry["old_path"]
                if old_p and old_p in file_bugfix_history and fp not in file_bugfix_history:
                    file_bugfix_history[fp] = deque(file_bugfix_history[old_p])
                if old_p and old_p in file_churn_history and fp not in file_churn_history:
                    file_churn_history[fp] = deque(file_churn_history[old_p])
                if rec["is_bug_fix"]:
                    file_bugfix_history[fp].append(c_dt)
                file_churn_history[fp].append((c_dt, int(entry["added"]) + int(entry["deleted"])))

    all_commits_df = pd.DataFrame(all_rows)
    if all_commits_df.empty:
        return all_commits_df, pd.DataFrame(), snapshots

    # Sample up to 400 walk-forward commits stratified by month, then attach S0..S5 scores.
    wf_candidates = all_commits_df[all_commits_df["in_walkforward"] == 1].copy()
    eval_df = _stratified_monthly_sample(wf_candidates, max_rows=max_eval_commits, seed=seed)
    if eval_df.empty:
        return all_commits_df, eval_df, snapshots

    eval_df["score_size_baseline"] = (eval_df["lines_added"] + eval_df["lines_deleted"]).astype(float)
    eval_df["score_files_baseline"] = eval_df["n_files"].astype(float)
    eval_df["score_max_file_nloc"] = eval_df["max_file_nloc"].astype(float)
    eval_df["score_max_file_ccn"] = eval_df["max_file_ccn"].astype(float)
    eval_df["score_touched_files_prior_bugfixes"] = eval_df["touched_files_prior_bugfixes"].astype(float)
    eval_df["score_author_experience"] = (-eval_df["author_prior_commits"]).astype(float)
    eval_df["score_churn_touched_files_90d"] = eval_df["churn_touched_files_90d"].astype(float)
    eval_df["score_file_model_max"] = eval_df["file_model_max"].astype(float)
    eval_df["score_file_model_mean"] = eval_df["file_model_mean"].astype(float)

    snap_by_cutoff = {s["cutoff"]: s for s in snapshots}
    phase8_scores: list[float] = []
    phase8_levels: list[str] = []
    phase8_needs_tests: list[int] = []
    if include_phase8:
        for _, row in eval_df.iterrows():
            c_hash = str(row["commit_hash"])
            snap = snap_by_cutoff[str(row["model_cutoff"])]
            sc, lvl, nt = _score_phase8_for_commit(
                row=row,
                touched_files=touched_by_hash[c_hash],
                tests_changed=bool(row["tests_changed"]),
                snapshot=snap,
            )
            phase8_scores.append(sc)
            phase8_levels.append(lvl)
            phase8_needs_tests.append(nt)
    else:
        phase8_scores = [0.0] * len(eval_df)
        phase8_levels = ["Low"] * len(eval_df)
        phase8_needs_tests = [0] * len(eval_df)

    eval_df["score_phase8"] = phase8_scores
    eval_df["phase8_level"] = phase8_levels
    eval_df["phase8_needs_extra_testing"] = phase8_needs_tests

    # Score S5 JIT per walk-forward cutoff, training strictly on commits with
    # commit_date + 90 days < test_cutoff_start (so outcome windows never overlap test period).
    all_dates = pd.to_datetime(all_commits_df["commit_date"], utc=True)
    eval_dates = pd.to_datetime(eval_df["commit_date"], utc=True)
    jit_preds = np.zeros(len(eval_df), dtype=float)
    eval_df["jit_train_max_outcome_end"] = ""

    for snap in snapshots:
        c_str = snap["cutoff"]
        c_dt = pd.Timestamp(snap["cutoff_dt"])
        mask_eval = eval_df["model_cutoff"] == c_str
        if not mask_eval.any():
            continue

        # Enforce strict purge: commit_date + 90d < c_dt -> commit_date < c_dt - 90d.
        train_cutoff_limit = c_dt - pd.Timedelta(days=window_days)
        mask_train = all_dates < train_cutoff_limit
        train_jit = all_commits_df.loc[mask_train].copy()

        if len(train_jit) >= 10 and train_jit["y"].nunique() >= 2:
            max_train_end = (all_dates.loc[mask_train].max() + pd.Timedelta(days=window_days)).isoformat()
            train_jit["label"] = train_jit["y"].astype(int)
            jit_model = fit_xgb(train_jit, variant="xgboost_small", feature_names=JIT_FEATURES)
            jit_preds[mask_eval.to_numpy()] = jit_model.predict_proba(
                eval_df.loc[mask_eval, JIT_FEATURES]
            )[:, 1]
            eval_df.loc[mask_eval, "jit_train_max_outcome_end"] = max_train_end
        else:
            fallback = float(train_jit["y"].mean()) if not train_jit.empty else 0.0
            jit_preds[mask_eval.to_numpy()] = fallback
            eval_df.loc[mask_eval, "jit_train_max_outcome_end"] = ""

    eval_df["score_jit"] = jit_preds
    return all_commits_df, eval_df, snapshots


def _block_bootstrap_summary(
    df: pd.DataFrame,
    n_boot: int = N_BOOTSTRAPS,
    seed: int = BOOT_SEED,
    include_repo_in_block: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute metrics + 30-day block bootstrap 95% CIs and paired ROC-AUC diffs vs S0."""
    if df.empty or df["y"].nunique() < 2:
        empty_rows = [
            {
                "scorer": sc,
                "roc_auc": float("nan"),
                "roc_auc_ci_low": float("nan"),
                "roc_auc_ci_high": float("nan"),
                "pr_auc": float("nan"),
                "pr_auc_ci_low": float("nan"),
                "pr_auc_ci_high": float("nan"),
                "precision_at_20": float("nan"),
                "precision_at_20_ci_low": float("nan"),
                "precision_at_20_ci_high": float("nan"),
                "lift_at_20": float("nan"),
                "lift_at_20_ci_low": float("nan"),
                "lift_at_20_ci_high": float("nan"),
            }
            for sc in SCORER_NAMES
        ]
        empty_paired = [
            {
                "scorer": sc,
                "baseline": "size_baseline",
                "mean_diff": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "excludes_zero_above": False,
                "n_blocks": 0,
            }
            for sc in SCORER_NAMES[1:]
        ]
        return pd.DataFrame(empty_rows), empty_paired

    work = df.copy()
    dates = pd.to_datetime(work["commit_date"], utc=True)
    if include_repo_in_block and "repo" in work.columns:
        repo_mins = dates.groupby(work["repo"]).transform("min")
        block_num = ((dates - repo_mins).dt.total_seconds() // (BLOCK_DAYS * 86400)).astype(int)
        work["_block"] = work["repo"].astype(str) + "::" + block_num.astype(str)
    else:
        min_dt = dates.min()
        work["_block"] = ((dates - min_dt).dt.total_seconds() // (BLOCK_DAYS * 86400)).astype(int).astype(str)

    y_all = work["y"].to_numpy(dtype=int)
    block_ids = sorted(work["_block"].unique())
    n_blocks = len(block_ids)

    y_by_block: list[np.ndarray] = []
    scores_by_block: dict[str, list[np.ndarray]] = {sc: [] for sc in SCORER_NAMES}
    for bid in block_ids:
        b_mask = work["_block"] == bid
        y_by_block.append(work.loc[b_mask, "y"].to_numpy(dtype=int))
        for sc in SCORER_NAMES:
            scores_by_block[sc].append(
                np.nan_to_num(work.loc[b_mask, f"score_{sc}"].to_numpy(dtype=float), nan=0.0)
            )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))

    boot_metrics: dict[str, dict[str, list[float]]] = {
        sc: {"roc_auc": [], "pr_auc": [], "precision_at_20": [], "lift_at_20": []}
        for sc in SCORER_NAMES
    }
    paired_diff_samples: dict[str, list[float]] = {sc: [] for sc in SCORER_NAMES[1:]}

    for draw in draws:
        yb = np.concatenate([y_by_block[i] for i in draw])
        if len(np.unique(yb)) < 2:
            continue
        roc_for_draw: dict[str, float] = {}
        for sc in SCORER_NAMES:
            sb = np.concatenate([scores_by_block[sc][i] for i in draw])
            em = evaluate_scores(yb, sb, frac=0.20, warn_single_class=False)
            boot_metrics[sc]["roc_auc"].append(em["roc_auc"])
            boot_metrics[sc]["pr_auc"].append(em["pr_auc"])
            boot_metrics[sc]["precision_at_20"].append(em["precision_at_10"])
            boot_metrics[sc]["lift_at_20"].append(em["lift_at_10"])
            roc_for_draw[sc] = em["roc_auc"]
        base_roc = roc_for_draw["size_baseline"]
        for sc in SCORER_NAMES[1:]:
            paired_diff_samples[sc].append(roc_for_draw[sc] - base_roc)

    summary_rows: list[dict[str, Any]] = []
    obs_roc: dict[str, float] = {}
    for sc in SCORER_NAMES:
        s_all = np.nan_to_num(work[f"score_{sc}"].to_numpy(dtype=float), nan=0.0)
        obs = evaluate_scores(y_all, s_all, frac=0.20, warn_single_class=False)
        obs_roc[sc] = obs["roc_auc"]
        bm = boot_metrics[sc]

        def _ci_pair(vals: list[float]) -> tuple[float, float]:
            if not vals:
                return float("nan"), float("nan")
            lo, hi = np.percentile(vals, [2.5, 97.5])
            return float(lo), float(hi)

        r_lo, r_hi = _ci_pair(bm["roc_auc"])
        p_lo, p_hi = _ci_pair(bm["pr_auc"])
        p20_lo, p20_hi = _ci_pair(bm["precision_at_20"])
        l20_lo, l20_hi = _ci_pair(bm["lift_at_20"])
        summary_rows.append(
            {
                "scorer": sc,
                "roc_auc": float(obs["roc_auc"]),
                "roc_auc_ci_low": r_lo,
                "roc_auc_ci_high": r_hi,
                "pr_auc": float(obs["pr_auc"]),
                "pr_auc_ci_low": p_lo,
                "pr_auc_ci_high": p_hi,
                "precision_at_20": float(obs["precision_at_10"]),
                "precision_at_20_ci_low": p20_lo,
                "precision_at_20_ci_high": p20_hi,
                "lift_at_20": float(obs["lift_at_10"]),
                "lift_at_20_ci_low": l20_lo,
                "lift_at_20_ci_high": l20_hi,
            }
        )

    paired_rows: list[dict[str, Any]] = []
    for sc in SCORER_NAMES[1:]:
        samples = paired_diff_samples[sc]
        obs_diff = float(obs_roc[sc] - obs_roc["size_baseline"])
        if not samples:
            lo, hi = float("nan"), float("nan")
            excludes_above = False
        else:
            lo_v, hi_v = np.percentile(samples, [2.5, 97.5])
            lo, hi = float(lo_v), float(hi_v)
            excludes_above = bool(lo > 0.0)
        paired_rows.append(
            {
                "scorer": sc,
                "baseline": "size_baseline",
                "mean_diff": obs_diff,
                "ci_low": lo,
                "ci_high": hi,
                "excludes_zero_above": excludes_above,
                "n_blocks": n_blocks,
            }
        )

    return pd.DataFrame(summary_rows), paired_rows


def decide_ship_rule(paired_pooled: Sequence[dict[str, Any]]) -> tuple[str, str]:
    """Select shipped PR scorer and status strictly per the Phase 10C ship rule."""
    validated_candidates = [
        item
        for item in paired_pooled
        if item["scorer"] in MODEL_BASED_SCORERS and bool(item.get("excludes_zero_above", False))
    ]
    if validated_candidates:
        best = max(validated_candidates, key=lambda item: float(item["mean_diff"]))
        return str(best["scorer"]), "validated"
    return "size_baseline", "heuristic"


def shuffled_outcome_sanity_check(
    eval_df: pd.DataFrame,
    n_seeds: int = 30,
) -> dict[str, Any]:
    """Run a 30-seed label-permutation null check on JIT/size features -> mean AUC near 0.50."""
    if eval_df.empty or eval_df["y"].nunique() < 2:
        return {"mean_auc": float("nan"), "sd_auc": float("nan"), "status": "SKIPPED"}

    # Chronological 60/40 commit split inside eval_df.
    ordered = eval_df.sort_values("commit_date").reset_index(drop=True)
    split_idx = max(20, int(len(ordered) * 0.60))
    train_part = ordered.iloc[:split_idx].copy()
    test_part = ordered.iloc[split_idx:].copy()
    if test_part["y"].nunique() < 2 or len(test_part) < 10:
        return {"mean_auc": float("nan"), "sd_auc": float("nan"), "status": "SKIPPED"}

    aucs: list[float] = []
    y_train_orig = train_part["y"].to_numpy(dtype=int)
    y_test = test_part["y"].to_numpy(dtype=int)

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        shuffled = train_part.copy()
        shuffled["label"] = rng.permutation(y_train_orig)
        if shuffled["label"].nunique() < 2:
            continue
        model = fit_xgb(shuffled, variant="xgboost_small", feature_names=JIT_FEATURES)
        preds = model.predict_proba(test_part[JIT_FEATURES])[:, 1]
        auc = evaluate_scores(y_test, preds, warn_single_class=False)["roc_auc"]
        if np.isfinite(auc):
            aucs.append(float(auc))

    mean_auc = float(np.mean(aucs)) if aucs else float("nan")
    sd_auc = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else float("nan")
    passed = bool(np.isfinite(mean_auc) and 0.40 <= mean_auc <= 0.60)
    return {
        "mean_auc": mean_auc,
        "sd_auc": sd_auc,
        "n_seeds": len(aucs),
        "status": "PASS" if passed else "FAIL",
    }


def _fmt_metric_ci(val: float, lo: float, hi: float) -> str:
    if not np.isfinite(val):
        return "nan"
    return f"{val:.3f} [{lo:.3f}, {hi:.3f}]"


def _format_backtest_table(summary_df: pd.DataFrame) -> str:
    rows = [
        {
            "scorer": str(r["scorer"]),
            "ROC-AUC": _fmt_metric_ci(r["roc_auc"], r["roc_auc_ci_low"], r["roc_auc_ci_high"]),
            "PR-AUC": _fmt_metric_ci(r["pr_auc"], r["pr_auc_ci_low"], r["pr_auc_ci_high"]),
            "P@20%": _fmt_metric_ci(
                r["precision_at_20"], r["precision_at_20_ci_low"], r["precision_at_20_ci_high"]
            ),
            "lift@20%": _fmt_metric_ci(
                r["lift_at_20"], r["lift_at_20_ci_low"], r["lift_at_20_ci_high"]
            ),
        }
        for _, r in summary_df.iterrows()
    ]
    return pd.DataFrame(rows).to_string(index=False)


def run_pr_backtest(
    repos: Sequence[tuple[str, str]] = POOLED_REPOS,
    repos_dir: Path = Path("data/repos"),
    features_dir: Path = Path("data/features"),
    cache_dir: Path | None = Path("data/features/cache"),
    n_boot: int = N_BOOTSTRAPS,
    seed: int = BOOT_SEED,
    include_phase8: bool = True,
    from_eval_csv: bool = False,
) -> dict[str, Any]:
    """Run Phase 10C retrospective PR/commit backtest across repositories."""
    eval_frames: list[pd.DataFrame] = []
    status_rows: list[dict[str, Any]] = []
    per_repo_results: dict[str, Any] = {}
    per_repo_nonbf_results: dict[str, Any] = {}

    for repo_short, folder_name in repos:
        repo_path = repos_dir / folder_name
        ds_csv = features_dir / f"{repo_short}_dataset.csv"
        out_csv = features_dir / f"{repo_short}_commit_eval.csv"

        if from_eval_csv and out_csv.is_file():
            eval_df = pd.read_csv(out_csv)
        else:
            if not repo_path.is_dir() or not ds_csv.is_file():
                logger.warning("Skipping %s (missing clone or dataset %s).", repo_short, ds_csv)
                continue

            logger.info("Building Phase 10C commit evaluation dataset for %s...", repo_short)
            commits_df = build_commit_table(repo_path=repo_path, cache_dir=cache_dir)
            dataset_df = pd.read_csv(ds_csv)
            lizard_db = cache_dir / f"{repo_path.name}_lizard_{features_module.FEATURE_SCHEMA_VERSION}.sqlite"

            _, eval_df, _ = build_commit_eval_data(
                repo_name=repo_short,
                repo_path=repo_path,
                commits_df=commits_df,
                dataset_df=dataset_df,
                lizard_db_path=lizard_db,
                include_phase8=include_phase8,
            )
            eval_df.to_csv(out_csv, index=False)

        n_commits = int(len(eval_df))
        n_pos = int(eval_df["y"].sum()) if not eval_df.empty else 0
        pos_rate = (n_pos / n_commits) if n_commits > 0 else 0.0
        status = "ok" if (n_commits >= MIN_REPO_COMMITS and n_pos >= MIN_REPO_POSITIVES) else "insufficient"

        eval_nonbf = eval_df[eval_df["is_bug_fix_commit"] == 0] if not eval_df.empty else eval_df
        n_nonbf = int(len(eval_nonbf))
        n_nonbf_pos = int(eval_nonbf["y"].sum()) if not eval_nonbf.empty else 0

        status_rows.append(
            {
                "repo": repo_short,
                "scored_commits": n_commits,
                "positives": n_pos,
                "positive_rate": round(pos_rate, 4),
                "non_bugfix_commits": n_nonbf,
                "non_bugfix_positives": n_nonbf_pos,
                "status": status,
            }
        )

        repo_sum, repo_paired = _block_bootstrap_summary(eval_df, n_boot=n_boot, seed=seed)
        per_repo_results[repo_short] = {
            "status": status,
            "summary": repo_sum.to_dict(orient="records"),
            "paired_vs_size": repo_paired,
        }
        nonbf_sum, nonbf_paired = _block_bootstrap_summary(eval_nonbf, n_boot=n_boot, seed=seed)
        per_repo_nonbf_results[repo_short] = {
            "n_commits": n_nonbf,
            "n_positives": n_nonbf_pos,
            "summary": nonbf_sum.to_dict(orient="records"),
            "paired_vs_size": nonbf_paired,
        }

        if status == "ok":
            eval_frames.append(eval_df)

    ok_repos = [r["repo"] for r in status_rows if r["status"] == "ok"]
    pooled_df = pd.concat(eval_frames, ignore_index=True) if eval_frames else pd.DataFrame()
    pooled_nonbf = (
        pooled_df[pooled_df["is_bug_fix_commit"] == 0].copy() if not pooled_df.empty else pd.DataFrame()
    )

    pooled_sum_df, pooled_paired = _block_bootstrap_summary(
        pooled_df, n_boot=n_boot, seed=seed, include_repo_in_block=True
    )
    pooled_nonbf_df, pooled_nonbf_paired = _block_bootstrap_summary(
        pooled_nonbf, n_boot=n_boot, seed=seed, include_repo_in_block=True
    )

    shipped_scorer, shipped_status = decide_ship_rule(pooled_paired)
    sanity_res = shuffled_outcome_sanity_check(pooled_df, n_seeds=30)

    return {
        "ok_repos": ok_repos,
        "status_table": status_rows,
        "per_repo": per_repo_results,
        "per_repo_non_bugfix": per_repo_nonbf_results,
        "pooled_all_commits": {
            "n_commits": int(len(pooled_df)),
            "n_positives": int(pooled_df["y"].sum()) if not pooled_df.empty else 0,
            "summary": pooled_sum_df.to_dict(orient="records"),
            "paired_vs_size": pooled_paired,
        },
        "pooled_non_bugfix_commits": {
            "n_commits": int(len(pooled_nonbf)),
            "n_positives": int(pooled_nonbf["y"].sum()) if not pooled_nonbf.empty else 0,
            "summary": pooled_nonbf_df.to_dict(orient="records"),
            "paired_vs_size": pooled_nonbf_paired,
        },
        "shuffled_outcome_check": sanity_res,
        "shipped_scorer": shipped_scorer,
        "shipped_status": shipped_status,
    }


def _build_backtest_standard_payload(
    res: dict[str, Any],
    report_name: str,
    paired_items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build canonical Phase 10D JSON payload merged with backtest-specific keys."""
    repos_payload = [
        {
            "name": str(r["repo"]),
            "cutoffs": None,
            "test_cutoffs": int(r["scored_commits"]),
            "valid_cutoffs": int(r["scored_commits"]),
            "positives": int(r["positives"]),
            "status": str(r["status"]),
            "non_bugfix_commits": int(r["non_bugfix_commits"]),
            "non_bugfix_positives": int(r["non_bugfix_positives"]),
        }
        for r in res.get("status_table", [])
    ]
    pooled_all = res["pooled_all_commits"]
    pooled_nonbf = res["pooled_non_bugfix_commits"]
    metrics_payload: dict[str, Any] = {
        "pooled_all": {str(r["scorer"]): dict(r) for r in pooled_all.get("summary", [])},
        "pooled_non_bugfix": {str(r["scorer"]): dict(r) for r in pooled_nonbf.get("summary", [])},
    }
    if "level_analysis" in res:
        metrics_payload["level_analysis"] = res["level_analysis"]

    comparisons_payload = []
    for item in paired_items:
        lo = item.get("ci_low")
        hi = item.get("ci_high")
        fin = (
            lo is not None
            and hi is not None
            and np.isfinite(float(lo))
            and np.isfinite(float(hi))
        )
        excl = bool(fin and (float(lo) > 0.0 or float(hi) < 0.0))
        comparisons_payload.append(
            {
                "name": f"{item['scorer']} vs {item['baseline']}",
                "scorer": item["scorer"],
                "baseline": item["baseline"],
                "mean_diff": item["mean_diff"],
                "ci_low": lo,
                "ci_high": hi,
                "excludes_zero": excl,
                "direction": item.get("direction") or direction_label(lo, hi),
                "n_blocks": int(item.get("n_blocks", 0)),
            }
        )

    sanity_payload = {
        "null_check": res.get("shuffled_outcome_check", {}),
        "split_integrity": {},
    }
    base = build_standard_report_payload(
        report_name=report_name,
        git_commit=_get_git_commit_hash(Path.cwd()),
        repos=repos_payload,
        metrics=metrics_payload,
        comparisons=comparisons_payload,
        sanity=sanity_payload,
        extra=res,
    )
    return base


def write_backtest_reports(
    res: dict[str, Any],
    md_path: Path = Path("docs/results_pr_backtest.md"),
    json_path: Path = Path("docs/results/pr_backtest.json"),
) -> tuple[Path, Path]:
    """Write docs/results_pr_backtest.md and docs/results/pr_backtest.json cleanly."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    status_df = pd.DataFrame(res["status_table"])
    pooled_all = res["pooled_all_commits"]
    pooled_nonbf = res["pooled_non_bugfix_commits"]
    sanity = res["shuffled_outcome_check"]
    payload = _build_backtest_standard_payload(res, "pr_backtest", pooled_all["paired_vs_size"])
    write_standard_report_json(json_path, payload)

    lines = [
        "# CodeRisk AI Phase 10C — Retrospective PR Risk & JIT Backtest",
        "",
        f"- **OK repos (`>= 150` scored commits and `>= 30` positives):** {', '.join(res['ok_repos']) if res['ok_repos'] else 'none'}",
        f"- **30-seed shuffled-outcome check:** mean AUC={sanity['mean_auc']:.3f} (sd={sanity['sd_auc']:.3f}) -> {sanity['status']}"
        if np.isfinite(sanity.get("mean_auc", float("nan")))
        else f"- **30-seed shuffled-outcome check:** {sanity.get('status', 'SKIPPED')}",
        "",
        "## Repository Sufficiency Summary",
        "",
        "```text",
        status_df.to_string(index=False),
        "```",
        "",
        f"## Pooled Results — All Scored Commits (n={pooled_all['n_commits']}, positives={pooled_all['n_positives']})",
        "",
        "```text",
        _format_backtest_table(pd.DataFrame(pooled_all["summary"])),
        "```",
        "",
        "Paired ROC-AUC vs `size_baseline` (30-day block bootstrap, 2000 resamples, seed 0):",
        "",
    ]
    for item in pooled_all["paired_vs_size"]:
        ans = "yes" if item["excludes_zero_above"] else "no"
        dir_lbl = direction_label(item["ci_low"], item["ci_high"])
        lines.append(
            f"- `{item['scorer']} vs size_baseline: diff {item['mean_diff']:+.3f}, "
            f"95% CI [{item['ci_low']:+.3f}, {item['ci_high']:+.3f}] -> {dir_lbl} | ci_low > 0? {ans} (blocks={item['n_blocks']})`"
        )

    lines.extend(
        [
            "",
            f"## Pooled Results — Excluding Bug-Fix Commits (n={pooled_nonbf['n_commits']}, positives={pooled_nonbf['n_positives']})",
            "",
            "```text",
            _format_backtest_table(pd.DataFrame(pooled_nonbf["summary"])),
            "```",
            "",
            "Paired ROC-AUC vs `size_baseline` (non-bugfix commits):",
            "",
        ]
    )
    for item in pooled_nonbf["paired_vs_size"]:
        ans = "yes" if item["excludes_zero_above"] else "no"
        dir_lbl = direction_label(item["ci_low"], item["ci_high"])
        lines.append(
            f"- `{item['scorer']} vs size_baseline: diff {item['mean_diff']:+.3f}, "
            f"95% CI [{item['ci_low']:+.3f}, {item['ci_high']:+.3f}] -> {dir_lbl} | ci_low > 0? {ans} (blocks={item['n_blocks']})`"
        )

    for repo_name, rdata in res["per_repo"].items():
        lines.extend(
            [
                "",
                f"## Repo: `{repo_name}` (`status={rdata['status']}`)",
                "",
                "```text",
                _format_backtest_table(pd.DataFrame(rdata["summary"])),
                "```",
            ]
        )

    lines.extend(
        [
            "",
            f"PR scorer shipped: {res['shipped_scorer']}, status: {res['shipped_status']}",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def attach_v2_baseline_scores(
    eval_df: pd.DataFrame,
    repo_path: Path | None = None,
    commits_df: pd.DataFrame | None = None,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Attach B1..B5 columns/scores to an existing commit_eval DataFrame without touching git complexity."""
    if eval_df.empty:
        return eval_df.copy(), False

    df = eval_df.copy()
    modified = False
    if "churn_touched_files_90d" not in df.columns:
        if commits_df is None:
            if repo_path is None:
                raise ValueError("repo_path or commits_df is required when churn_touched_files_90d is missing.")
            commits_df = build_commit_table(repo_path=repo_path, cache_dir=cache_dir)
        churn_map = compute_touched_files_churn_90d_map(commits_df)
        df["churn_touched_files_90d"] = [
            int(churn_map.get(str(h), 0)) for h in df["commit_hash"]
        ]
        modified = True

    df["score_max_file_nloc"] = pd.to_numeric(df["max_file_nloc"], errors="coerce").astype(float)
    df["score_max_file_ccn"] = pd.to_numeric(df["max_file_ccn"], errors="coerce").astype(float)
    df["score_touched_files_prior_bugfixes"] = pd.to_numeric(
        df["touched_files_prior_bugfixes"], errors="coerce"
    ).astype(float)
    df["score_author_experience"] = (
        -pd.to_numeric(df["author_prior_commits"], errors="coerce")
    ).astype(float)
    df["score_churn_touched_files_90d"] = pd.to_numeric(
        df["churn_touched_files_90d"], errors="coerce"
    ).astype(float)
    return df, modified


def _assign_block_ids(df: pd.DataFrame, include_repo_in_block: bool = False) -> pd.Series:
    """Assign deterministic 30-day block IDs matching v1 block bootstrap."""
    dates = pd.to_datetime(df["commit_date"], utc=True)
    if include_repo_in_block and "repo" in df.columns:
        repo_mins = dates.groupby(df["repo"]).transform("min")
        block_num = ((dates - repo_mins).dt.total_seconds() // (BLOCK_DAYS * 86400)).astype(int)
        return df["repo"].astype(str) + "::" + block_num.astype(str)
    min_dt = dates.min()
    return ((dates - min_dt).dt.total_seconds() // (BLOCK_DAYS * 86400)).astype(int).astype(str)


def _direction_label(ci_low: float, ci_high: float) -> str:
    """Return 'model better', 'model worse', or 'not significant' from 95% CI."""
    if not (np.isfinite(ci_low) and np.isfinite(ci_high)):
        return "not significant"
    if ci_low > 0.0:
        return "model better"
    if ci_high < 0.0:
        return "model worse"
    return "not significant"


def compute_v2_block_bootstrap_summary(
    df: pd.DataFrame,
    scorer_names: Sequence[str] = V2_SCORER_NAMES,
    baselines: Sequence[str] = V2_BASELINES,
    models: Sequence[str] = MODEL_BASED_SCORERS,
    n_boot: int = N_BOOTSTRAPS,
    seed: int = BOOT_SEED,
    include_repo_in_block: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute metrics + 30-day block bootstrap 95% CIs and paired ROC-AUC diffs vs every baseline."""
    if df.empty or df["y"].nunique() < 2:
        empty_rows = [
            {
                "scorer": sc,
                "roc_auc": float("nan"),
                "roc_auc_ci_low": float("nan"),
                "roc_auc_ci_high": float("nan"),
                "pr_auc": float("nan"),
                "pr_auc_ci_low": float("nan"),
                "pr_auc_ci_high": float("nan"),
                "precision_at_20": float("nan"),
                "precision_at_20_ci_low": float("nan"),
                "precision_at_20_ci_high": float("nan"),
                "lift_at_20": float("nan"),
                "lift_at_20_ci_low": float("nan"),
                "lift_at_20_ci_high": float("nan"),
            }
            for sc in scorer_names
        ]
        empty_paired = [
            {
                "scorer": m,
                "baseline": b,
                "mean_diff": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "excludes_zero_above": False,
                "direction": "not significant",
                "n_blocks": 0,
            }
            for m in models
            for b in baselines
        ]
        return pd.DataFrame(empty_rows), empty_paired

    work = df.copy()
    work["_block"] = _assign_block_ids(work, include_repo_in_block=include_repo_in_block)

    y_all = work["y"].to_numpy(dtype=int)
    block_ids = sorted(work["_block"].unique())
    n_blocks = len(block_ids)

    y_by_block: list[np.ndarray] = []
    scores_mat_by_block: list[np.ndarray] = []
    for bid in block_ids:
        b_mask = work["_block"] == bid
        y_by_block.append(work.loc[b_mask, "y"].to_numpy(dtype=int))
        block_cols = [
            np.nan_to_num(work.loc[b_mask, f"score_{sc}"].to_numpy(dtype=float), nan=0.0)
            for sc in scorer_names
        ]
        scores_mat_by_block.append(np.column_stack(block_cols))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))

    boot_metrics: dict[str, dict[str, list[float]]] = {
        sc: {"roc_auc": [], "pr_auc": [], "precision_at_20": [], "lift_at_20": []}
        for sc in scorer_names
    }
    paired_diff_samples: dict[tuple[str, str], list[float]] = {
        (m, b): [] for m in models for b in baselines
    }

    for draw in draws:
        yb = np.concatenate([y_by_block[i] for i in draw])
        n_pos = int(yb.sum())
        n_tot = len(yb)
        if n_pos == 0 or n_pos == n_tot:
            continue
        sb_mat = np.concatenate([scores_mat_by_block[i] for i in draw], axis=0).T
        rocs = _fast_roc_auc_batch(yb, sb_mat)
        base_rate = n_pos / n_tot
        top_k = min(n_tot, max(1, int(round(n_tot * 0.20))))
        roc_for_draw: dict[str, float] = {}
        for idx_sc, sc in enumerate(scorer_names):
            sb = sb_mat[idx_sc]
            roc_v = float(rocs[idx_sc])
            pr_v = _fast_pr_auc(yb, sb)
            p20 = float(yb[np.argsort(-sb, kind="mergesort")[:top_k]].mean())
            l20 = float(p20 / base_rate)
            boot_metrics[sc]["roc_auc"].append(roc_v)
            boot_metrics[sc]["pr_auc"].append(pr_v)
            boot_metrics[sc]["precision_at_20"].append(p20)
            boot_metrics[sc]["lift_at_20"].append(l20)
            roc_for_draw[sc] = roc_v
        for m in models:
            for b in baselines:
                paired_diff_samples[(m, b)].append(roc_for_draw[m] - roc_for_draw[b])

    def _ci_pair(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return float("nan"), float("nan")
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)

    summary_rows: list[dict[str, Any]] = []
    obs_roc: dict[str, float] = {}
    for sc in scorer_names:
        s_all = np.nan_to_num(work[f"score_{sc}"].to_numpy(dtype=float), nan=0.0)
        obs = evaluate_scores(y_all, s_all, frac=0.20, warn_single_class=False)
        obs_roc[sc] = obs["roc_auc"]
        bm = boot_metrics[sc]
        r_lo, r_hi = _ci_pair(bm["roc_auc"])
        p_lo, p_hi = _ci_pair(bm["pr_auc"])
        p20_lo, p20_hi = _ci_pair(bm["precision_at_20"])
        l20_lo, l20_hi = _ci_pair(bm["lift_at_20"])
        summary_rows.append(
            {
                "scorer": sc,
                "roc_auc": float(obs["roc_auc"]),
                "roc_auc_ci_low": r_lo,
                "roc_auc_ci_high": r_hi,
                "pr_auc": float(obs["pr_auc"]),
                "pr_auc_ci_low": p_lo,
                "pr_auc_ci_high": p_hi,
                "precision_at_20": float(obs["precision_at_10"]),
                "precision_at_20_ci_low": p20_lo,
                "precision_at_20_ci_high": p20_hi,
                "lift_at_20": float(obs["lift_at_10"]),
                "lift_at_20_ci_low": l20_lo,
                "lift_at_20_ci_high": l20_hi,
            }
        )

    paired_rows: list[dict[str, Any]] = []
    for m in models:
        for b in baselines:
            samples = paired_diff_samples[(m, b)]
            obs_diff = float(obs_roc[m] - obs_roc[b])
            lo, hi = _ci_pair(samples)
            excludes_above = bool(np.isfinite(lo) and lo > 0.0)
            paired_rows.append(
                {
                    "scorer": m,
                    "baseline": b,
                    "mean_diff": obs_diff,
                    "ci_low": lo,
                    "ci_high": hi,
                    "excludes_zero_above": excludes_above,
                    "direction": _direction_label(lo, hi),
                    "n_blocks": n_blocks,
                }
            )

    return pd.DataFrame(summary_rows), paired_rows


def decide_ship_rule_v2(
    paired_pooled: Sequence[dict[str, Any]],
    summary_pooled: Sequence[dict[str, Any]],
    baselines: Sequence[str] = V2_BASELINES,
) -> tuple[str, str, list[str]]:
    """Select shipped PR scorer, status, and unbeaten baselines per Phase 10C Amendment A1."""
    roc_map = {str(r["scorer"]): float(r["roc_auc"]) for r in summary_pooled}
    beats_lookup: dict[tuple[str, str], bool] = {
        (str(item["scorer"]), str(item["baseline"])): bool(item.get("excludes_zero_above", False))
        for item in paired_pooled
    }

    fully_validated = [
        m for m in MODEL_BASED_SCORERS if all(beats_lookup.get((m, b), False) for b in baselines)
    ]
    if fully_validated:
        best = max(fully_validated, key=lambda m: roc_map.get(m, float("-inf")))
        return str(best), "validated", []

    partial_candidates = [
        m
        for m in MODEL_BASED_SCORERS
        if beats_lookup.get((m, "size_baseline"), False)
        and beats_lookup.get((m, "files_baseline"), False)
    ]
    if partial_candidates:
        best = max(
            partial_candidates,
            key=lambda m: (
                sum(1 for b in baselines if beats_lookup.get((m, b), False)),
                roc_map.get(m, float("-inf")),
            ),
        )
        unbeaten = [b for b in baselines if not beats_lookup.get((best, b), False)]
        return str(best), "partially validated", unbeaten

    return "size_baseline", "heuristic", list(baselines)


def _compute_repo_beat_counts(
    per_repo_summaries: dict[str, list[dict[str, Any]]],
    ok_repos: Sequence[str],
    models: Sequence[str] = MODEL_BASED_SCORERS,
    baselines: Sequence[str] = V2_BASELINES,
) -> list[dict[str, Any]]:
    """Count in how many OK repos each model scorer's ROC-AUC point estimate beats each baseline."""
    rows: list[dict[str, Any]] = []
    n_repos = len(ok_repos)
    for m in models:
        for b in baselines:
            wins = 0
            winning_repos: list[str] = []
            for repo_name in ok_repos:
                summary_map = {
                    str(item["scorer"]): float(item["roc_auc"])
                    for item in per_repo_summaries.get(repo_name, [])
                }
                m_val = summary_map.get(m, float("nan"))
                b_val = summary_map.get(b, float("nan"))
                if np.isfinite(m_val) and np.isfinite(b_val) and m_val > b_val:
                    wins += 1
                    winning_repos.append(repo_name)
            rows.append(
                {
                    "scorer": m,
                    "baseline": b,
                    "wins": wins,
                    "total_repos": n_repos,
                    "winning_repos": winning_repos,
                }
            )
    return rows


def _bootstrap_level_rates(
    df: pd.DataFrame,
    n_boot: int = N_BOOTSTRAPS,
    seed: int = BOOT_SEED,
    include_repo_in_block: bool = False,
) -> dict[str, Any]:
    """Compute observed High/Medium/Low outcome rates + High/Low ratio with 30-day block bootstrap CIs."""
    levels = ("High", "Medium", "Low")
    if df.empty:
        return {
            "counts": {lv: 0 for lv in levels},
            "positives": {lv: 0 for lv in levels},
            "rates": {lv: {"rate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")} for lv in levels},
            "high_low_ratio": {"ratio": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")},
        }

    work = df.copy()
    work["_block"] = _assign_block_ids(work, include_repo_in_block=include_repo_in_block)
    block_ids = sorted(work["_block"].unique())
    n_blocks = len(block_ids)

    y_by_block: list[np.ndarray] = []
    lvl_by_block: list[np.ndarray] = []
    for bid in block_ids:
        b_mask = work["_block"] == bid
        y_by_block.append(work.loc[b_mask, "y"].to_numpy(dtype=int))
        lvl_by_block.append(work.loc[b_mask, "_level"].to_numpy(dtype=str))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))

    boot_rates: dict[str, list[float]] = {lv: [] for lv in levels}
    boot_ratios: list[float] = []
    for draw in draws:
        yb = np.concatenate([y_by_block[i] for i in draw])
        lb = np.concatenate([lvl_by_block[i] for i in draw])
        draw_rates: dict[str, float] = {}
        for lv in levels:
            mask = lb == lv
            if mask.any():
                val = float(yb[mask].mean())
                boot_rates[lv].append(val)
                draw_rates[lv] = val
            else:
                draw_rates[lv] = float("nan")
        hi_r = draw_rates["High"]
        lo_r = draw_rates["Low"]
        if np.isfinite(hi_r) and np.isfinite(lo_r) and lo_r > 0.0:
            boot_ratios.append(float(hi_r / lo_r))

    def _ci_pair(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return float("nan"), float("nan")
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)

    y_all = work["y"].to_numpy(dtype=int)
    l_all = work["_level"].to_numpy(dtype=str)
    counts: dict[str, int] = {}
    positives: dict[str, int] = {}
    rates: dict[str, dict[str, float]] = {}
    for lv in levels:
        mask = l_all == lv
        counts[lv] = int(mask.sum())
        positives[lv] = int(y_all[mask].sum()) if mask.any() else 0
        obs_rate = float(y_all[mask].mean()) if mask.any() else float("nan")
        ci_l, ci_h = _ci_pair(boot_rates[lv])
        rates[lv] = {"rate": obs_rate, "ci_low": ci_l, "ci_high": ci_h}

    obs_hi = rates["High"]["rate"]
    obs_lo = rates["Low"]["rate"]
    obs_ratio = float(obs_hi / obs_lo) if (np.isfinite(obs_hi) and np.isfinite(obs_lo) and obs_lo > 0.0) else float("nan")
    r_lo, r_hi = _ci_pair(boot_ratios)
    return {
        "counts": counts,
        "positives": positives,
        "rates": rates,
        "high_low_ratio": {"ratio": obs_ratio, "ci_low": r_lo, "ci_high": r_hi},
        "n_blocks": n_blocks,
    }


def compute_level_analysis(
    eval_dfs_by_repo: dict[str, pd.DataFrame],
    ok_repos: Sequence[str],
    scorer: str,
    n_boot: int = N_BOOTSTRAPS,
    seed: int = BOOT_SEED,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Classify each repo's commits using its own score distribution percentiles and compute outcome rates."""
    score_col = f"score_{scorer}"
    per_repo_levels: dict[str, Any] = {}
    ref_dists: dict[str, dict[str, Any]] = {}
    ok_leveled_frames: list[pd.DataFrame] = []

    for repo_name, df in eval_dfs_by_repo.items():
        if df.empty:
            continue
        scores = np.nan_to_num(df[score_col].to_numpy(dtype=float), nan=0.0)
        sorted_scores = sorted(float(s) for s in scores)
        p70 = float(np.percentile(scores, 70.0))
        p90 = float(np.percentile(scores, 90.0))
        pcts = np.array([float(np.mean(scores <= s)) for s in scores], dtype=float)
        levels = np.where(pcts >= 0.90, "High", np.where(pcts >= 0.70, "Medium", "Low"))

        leveled_df = df.copy()
        leveled_df["_level"] = levels
        ref_dists[repo_name] = {
            "repo": repo_name,
            "scorer": scorer,
            "n_commits": len(sorted_scores),
            "p70": p70,
            "p90": p90,
            "reference_scores": sorted_scores,
        }
        per_repo_levels[repo_name] = _bootstrap_level_rates(
            leveled_df, n_boot=n_boot, seed=seed, include_repo_in_block=False
        )
        if repo_name in ok_repos:
            ok_leveled_frames.append(leveled_df)

    pooled_df = pd.concat(ok_leveled_frames, ignore_index=True) if ok_leveled_frames else pd.DataFrame()
    pooled_levels = _bootstrap_level_rates(
        pooled_df, n_boot=n_boot, seed=seed, include_repo_in_block=True
    )
    return {
        "scorer": scorer,
        "cutoffs_heuristic": True,
        "pooled": pooled_levels,
        "per_repo": per_repo_levels,
    }, ref_dists


def save_scorer_reference_distributions(
    ref_dists: dict[str, dict[str, Any]],
    scorer: str,
    repos: Sequence[tuple[str, str]] = POOLED_REPOS,
    models_dir: Path = Path("data/models"),
) -> list[Path]:
    """Save each repo's reference score distribution JSON next to saved model artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    folder_by_short = {short: folder for short, folder in repos}
    for repo_short, payload in ref_dists.items():
        short_path = models_dir / f"{repo_short}_{scorer}_ref.json"
        short_path.write_text(json.dumps(_clean_json_value(payload), indent=2), encoding="utf-8")
        written.append(short_path)

        folder = folder_by_short.get(repo_short)
        if folder and (models_dir / f"{folder}.json").is_file():
            folder_path = models_dir / f"{folder}_{scorer}_ref.json"
            folder_path.write_text(json.dumps(_clean_json_value(payload), indent=2), encoding="utf-8")
            written.append(folder_path)
    return written


def run_pr_backtest_v2(
    repos: Sequence[tuple[str, str]] = POOLED_REPOS,
    repos_dir: Path = Path("data/repos"),
    features_dir: Path = Path("data/features"),
    cache_dir: Path = Path("data/features/cache"),
    models_dir: Path = Path("data/models"),
    n_boot: int = N_BOOTSTRAPS,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Run Phase 10C Amendment A1 backtest reusing existing commit_eval CSVs without git rework."""
    eval_dfs_by_repo: dict[str, pd.DataFrame] = {}
    ok_eval_frames: list[pd.DataFrame] = []
    status_rows: list[dict[str, Any]] = []
    per_repo_results: dict[str, Any] = {}
    per_repo_nonbf_results: dict[str, Any] = {}
    per_repo_summaries: dict[str, list[dict[str, Any]]] = {}

    for repo_short, folder_name in repos:
        eval_csv = features_dir / f"{repo_short}_commit_eval.csv"
        repo_path = repos_dir / folder_name
        if eval_csv.is_file():
            raw_eval_df = pd.read_csv(eval_csv)
            eval_df, modified = attach_v2_baseline_scores(
                raw_eval_df,
                repo_path=repo_path if repo_path.is_dir() else None,
                cache_dir=cache_dir,
            )
            if modified:
                eval_df.to_csv(eval_csv, index=False)
                logger.info("Updated %s with churn_touched_files_90d.", eval_csv)
        else:
            ds_csv = features_dir / f"{repo_short}_dataset.csv"
            if not repo_path.is_dir() or not ds_csv.is_file():
                logger.warning("Skipping %s (missing eval CSV and repo/dataset).", repo_short)
                continue
            commits_df = build_commit_table(repo_path=repo_path, cache_dir=cache_dir)
            dataset_df = pd.read_csv(ds_csv)
            lizard_db = cache_dir / f"{repo_path.name}_lizard_{features_module.FEATURE_SCHEMA_VERSION}.sqlite"
            _, built_df, _ = build_commit_eval_data(
                repo_name=repo_short,
                repo_path=repo_path,
                commits_df=commits_df,
                dataset_df=dataset_df,
                lizard_db_path=lizard_db,
            )
            eval_df, _ = attach_v2_baseline_scores(built_df, commits_df=commits_df)
            eval_df.to_csv(eval_csv, index=False)

        eval_dfs_by_repo[repo_short] = eval_df
        n_commits = int(len(eval_df))
        n_pos = int(eval_df["y"].sum()) if not eval_df.empty else 0
        pos_rate = (n_pos / n_commits) if n_commits > 0 else 0.0
        status = "ok" if (n_commits >= MIN_REPO_COMMITS and n_pos >= MIN_REPO_POSITIVES) else "insufficient"

        eval_nonbf = eval_df[eval_df["is_bug_fix_commit"] == 0] if not eval_df.empty else eval_df
        n_nonbf = int(len(eval_nonbf))
        n_nonbf_pos = int(eval_nonbf["y"].sum()) if not eval_nonbf.empty else 0

        status_rows.append(
            {
                "repo": repo_short,
                "scored_commits": n_commits,
                "positives": n_pos,
                "positive_rate": round(pos_rate, 4),
                "non_bugfix_commits": n_nonbf,
                "non_bugfix_positives": n_nonbf_pos,
                "status": status,
            }
        )

        repo_sum, repo_paired = compute_v2_block_bootstrap_summary(eval_df, n_boot=n_boot, seed=seed)
        repo_sum_records = repo_sum.to_dict(orient="records")
        per_repo_summaries[repo_short] = repo_sum_records
        per_repo_results[repo_short] = {
            "status": status,
            "summary": repo_sum_records,
            "paired_vs_baselines": repo_paired,
        }
        nonbf_sum, nonbf_paired = compute_v2_block_bootstrap_summary(eval_nonbf, n_boot=n_boot, seed=seed)
        per_repo_nonbf_results[repo_short] = {
            "n_commits": n_nonbf,
            "n_positives": n_nonbf_pos,
            "summary": nonbf_sum.to_dict(orient="records"),
            "paired_vs_baselines": nonbf_paired,
        }

        if status == "ok":
            ok_eval_frames.append(eval_df)

    ok_repos = [r["repo"] for r in status_rows if r["status"] == "ok"]
    pooled_df = pd.concat(ok_eval_frames, ignore_index=True) if ok_eval_frames else pd.DataFrame()
    pooled_nonbf = (
        pooled_df[pooled_df["is_bug_fix_commit"] == 0].copy() if not pooled_df.empty else pd.DataFrame()
    )

    pooled_sum_df, pooled_paired = compute_v2_block_bootstrap_summary(
        pooled_df, n_boot=n_boot, seed=seed, include_repo_in_block=True
    )
    pooled_nonbf_df, pooled_nonbf_paired = compute_v2_block_bootstrap_summary(
        pooled_nonbf, n_boot=n_boot, seed=seed, include_repo_in_block=True
    )

    pooled_sum_records = pooled_sum_df.to_dict(orient="records")
    shipped_scorer, shipped_status, unbeaten_baselines = decide_ship_rule_v2(
        pooled_paired, pooled_sum_records
    )
    repo_beat_counts = _compute_repo_beat_counts(per_repo_summaries, ok_repos)
    level_analysis, ref_dists = compute_level_analysis(
        eval_dfs_by_repo=eval_dfs_by_repo,
        ok_repos=ok_repos,
        scorer=shipped_scorer,
        n_boot=n_boot,
        seed=seed,
    )
    ref_paths = save_scorer_reference_distributions(
        ref_dists=ref_dists,
        scorer=shipped_scorer,
        repos=repos,
        models_dir=models_dir,
    )

    return {
        "amendment": "A1",
        "outcome_definition": "a later bug-fix commit touches one of the same files within 90 days",
        "ok_repos": ok_repos,
        "status_table": status_rows,
        "per_repo": per_repo_results,
        "per_repo_non_bugfix": per_repo_nonbf_results,
        "pooled_all_commits": {
            "n_commits": int(len(pooled_df)),
            "n_positives": int(pooled_df["y"].sum()) if not pooled_df.empty else 0,
            "summary": pooled_sum_records,
            "paired_vs_baselines": pooled_paired,
        },
        "pooled_non_bugfix_commits": {
            "n_commits": int(len(pooled_nonbf)),
            "n_positives": int(pooled_nonbf["y"].sum()) if not pooled_nonbf.empty else 0,
            "summary": pooled_nonbf_df.to_dict(orient="records"),
            "paired_vs_baselines": pooled_nonbf_paired,
        },
        "repo_beat_counts": repo_beat_counts,
        "level_analysis": level_analysis,
        "reference_distribution_files": [str(p) for p in ref_paths],
        "shipped_scorer": shipped_scorer,
        "shipped_status": shipped_status,
        "unbeaten_baselines": unbeaten_baselines,
    }


def write_backtest_v2_reports(
    res: dict[str, Any],
    md_path: Path = Path("docs/results_pr_backtest_v2.md"),
    json_path: Path = Path("docs/results/pr_backtest_v2.json"),
) -> tuple[Path, Path]:
    """Write Amendment A1 docs/results_pr_backtest_v2.md and docs/results/pr_backtest_v2.json."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    status_df = pd.DataFrame(res["status_table"])
    pooled_all = res["pooled_all_commits"]
    pooled_nonbf = res["pooled_non_bugfix_commits"]
    payload = _build_backtest_standard_payload(res, "pr_backtest_v2", pooled_all["paired_vs_baselines"])
    write_standard_report_json(json_path, payload)
    shipped_scorer = str(res["shipped_scorer"])
    shipped_status = str(res["shipped_status"])
    unbeaten = list(res.get("unbeaten_baselines", []))
    lvl = res["level_analysis"]

    def _fmt_rate_ci(item: dict[str, Any]) -> str:
        return _fmt_metric_ci(float(item["rate"]), float(item["ci_low"]), float(item["ci_high"]))

    lines: list[str] = [
        "# CodeRisk AI Phase 10C Amendment A1 — Strengthened PR Backtest (v2)",
        "",
        "- **Outcome measured:** a later bug-fix commit touches one of the same files within 90 days.",
        f"- **OK repos (`>= 150` scored commits and `>= 30` positives):** {', '.join(res['ok_repos']) if res['ok_repos'] else 'none'}",
        "",
        "## Repository Sufficiency Summary",
        "",
        "```text",
        status_df.to_string(index=False),
        "```",
        "",
        f"## Pooled Results — All Scored Commits (n={pooled_all['n_commits']}, positives={pooled_all['n_positives']})",
        "",
        "```text",
        _format_backtest_table(pd.DataFrame(pooled_all["summary"])),
        "```",
        "",
        "Paired ROC-AUC Differences vs All Baselines (30-day block bootstrap, 2000 resamples, seed 0):",
        "",
    ]
    for item in pooled_all["paired_vs_baselines"]:
        lines.append(
            f"- `{item['scorer']} vs {item['baseline']}: diff {item['mean_diff']:+.3f}, "
            f"95% CI [{item['ci_low']:+.3f}, {item['ci_high']:+.3f}] -> {item['direction']} "
            f"(blocks={item['n_blocks']})`"
        )

    lines.extend(
        [
            "",
            f"## Pooled Results — Excluding Bug-Fix Commits (n={pooled_nonbf['n_commits']}, positives={pooled_nonbf['n_positives']})",
            "",
            "```text",
            _format_backtest_table(pd.DataFrame(pooled_nonbf["summary"])),
            "```",
            "",
            "Paired ROC-AUC Differences vs All Baselines (non-bugfix commits):",
            "",
        ]
    )
    for item in pooled_nonbf["paired_vs_baselines"]:
        lines.append(
            f"- `{item['scorer']} vs {item['baseline']}: diff {item['mean_diff']:+.3f}, "
            f"95% CI [{item['ci_low']:+.3f}, {item['ci_high']:+.3f}] -> {item['direction']} "
            f"(blocks={item['n_blocks']})`"
        )

    count_rows = [
        {
            "scorer": str(r["scorer"]),
            "baseline": str(r["baseline"]),
            "repos_better": f"{r['wins']}/{r['total_repos']}",
            "winning_repos": ", ".join(r["winning_repos"]) if r["winning_repos"] else "none",
        }
        for r in res["repo_beat_counts"]
    ]
    lines.extend(
        [
            "",
            "## Per-Repo Point-Estimate Wins (Non-Gating)",
            "",
            "```text",
            pd.DataFrame(count_rows).to_string(index=False),
            "```",
            "",
            f"## Level Analysis — `{shipped_scorer}` (Heuristic Percentile Cut-offs: High >= 90th, Medium >= 70th, Low < 70th)",
            "",
            "> **Note:** Level cut-offs (`>= 90th`, `>= 70th`, `< 70th` of each repository's backtest score distribution) are **heuristic** regardless of the scorer's validation status.",
            "",
        ]
    )

    level_table_rows: list[dict[str, Any]] = []
    pooled_lv = lvl["pooled"]
    pooled_ratio = pooled_lv["high_low_ratio"]
    level_table_rows.append(
        {
            "scope": "POOLED",
            "n_H/M/L": f"{pooled_lv['counts']['High']}/{pooled_lv['counts']['Medium']}/{pooled_lv['counts']['Low']}",
            "High_rate": _fmt_rate_ci(pooled_lv["rates"]["High"]),
            "Medium_rate": _fmt_rate_ci(pooled_lv["rates"]["Medium"]),
            "Low_rate": _fmt_rate_ci(pooled_lv["rates"]["Low"]),
            "High/Low_ratio": _fmt_metric_ci(
                float(pooled_ratio["ratio"]),
                float(pooled_ratio["ci_low"]),
                float(pooled_ratio["ci_high"]),
            ),
        }
    )
    for repo_name, r_lv in lvl["per_repo"].items():
        r_ratio = r_lv["high_low_ratio"]
        level_table_rows.append(
            {
                "scope": repo_name,
                "n_H/M/L": f"{r_lv['counts']['High']}/{r_lv['counts']['Medium']}/{r_lv['counts']['Low']}",
                "High_rate": _fmt_rate_ci(r_lv["rates"]["High"]),
                "Medium_rate": _fmt_rate_ci(r_lv["rates"]["Medium"]),
                "Low_rate": _fmt_rate_ci(r_lv["rates"]["Low"]),
                "High/Low_ratio": _fmt_metric_ci(
                    float(r_ratio["ratio"]),
                    float(r_ratio["ci_low"]),
                    float(r_ratio["ci_high"]),
                ),
            }
        )
    lines.extend(
        [
            "```text",
            pd.DataFrame(level_table_rows).to_string(index=False),
            "```",
        ]
    )

    for repo_name, rdata in res["per_repo"].items():
        lines.extend(
            [
                "",
                f"## Repo: `{repo_name}` (`status={rdata['status']}`)",
                "",
                "```text",
                _format_backtest_table(pd.DataFrame(rdata["summary"])),
                "```",
            ]
        )

    ship_line = f"PR scorer shipped: {shipped_scorer}, status: {shipped_status}"
    if shipped_status == "partially validated" and unbeaten:
        ship_line += f" (did not beat: {', '.join(unbeaten)})"
    lines.extend(["", ship_line, ""])

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Phase 10C retrospective PR risk & JIT backtest.")
    parser.add_argument("--repos-dir", type=Path, default=Path("data/repos"))
    parser.add_argument("--features-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/features/cache"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--n-boot", type=int, default=N_BOOTSTRAPS)
    parser.add_argument("--md", type=Path, default=Path("docs/results_pr_backtest.md"))
    parser.add_argument("--json", type=Path, default=Path("docs/results/pr_backtest.json"))
    parser.add_argument("--no-phase8", action="store_true")
    parser.add_argument("--v2", action="store_true", help="Run Amendment A1 v2 backtest using existing commit_eval CSVs.")
    parser.add_argument("--from-eval-csv", action="store_true", help="Reuse existing *_commit_eval.csv files instead of rebuilding.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)
    if args.v2:
        md_target = Path("docs/results_pr_backtest_v2.md") if args.md == Path("docs/results_pr_backtest.md") else args.md
        json_target = (
            Path("docs/results/pr_backtest_v2.json")
            if args.json == Path("docs/results/pr_backtest.json")
            else args.json
        )
        res = run_pr_backtest_v2(
            repos_dir=args.repos_dir,
            features_dir=args.features_dir,
            cache_dir=args.cache_dir,
            models_dir=args.models_dir,
            n_boot=args.n_boot,
        )
        md_p, json_p = write_backtest_v2_reports(res, md_path=md_target, json_path=json_target)
    else:
        res = run_pr_backtest(
            repos_dir=args.repos_dir,
            features_dir=args.features_dir,
            cache_dir=args.cache_dir,
            n_boot=args.n_boot,
            include_phase8=not args.no_phase8,
            from_eval_csv=args.from_eval_csv,
        )
        md_p, json_p = write_backtest_reports(res, md_path=args.md, json_path=args.json)
    print(md_p.read_text(encoding="utf-8"))
    logger.info("Wrote %s and %s", md_p, json_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
