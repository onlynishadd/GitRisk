from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any, Sequence

import lizard
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from backend.ml.evaluate import drop_generated
from backend.ml.explain import _function_flags, compute_shap, explain_file, load_model
from backend.ml.train import (
    _clean_json_value,
    fit_xgb,
    resolve_active_features,
    save_model_artifacts,
)
from backend.pipeline.dataset import build_dataset, make_cutoffs
from backend.pipeline.features import (
    HISTORY_COLUMNS,
    PRIOR_BUGFIX_COLUMNS,
    _is_included_source_file,
    _normalize_repo_path,
    build_feature_table_from_commits,
    compute_complexity_metrics,
    is_generated_data,
)
from backend.pipeline.ingest import get_commit_date_range, run_git
from backend.pipeline.labeling import is_bug_fix
from backend.pipeline.mine import _parse_numstat_z_tokens, build_commit_table

logger = logging.getLogger(__name__)

SCORER: str = "jit"
SCORER_STATUS: str = "partially validated"
UNBEATEN_BASELINES: tuple[str, ...] = (
    "max_file_nloc",
    "touched_files_prior_bugfixes",
    "churn_touched_files_90d",
)
JIT_FEATURE_ORDER: list[str] = [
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

HIGH_PERCENTILE: float = 0.90
MEDIUM_PERCENTILE: float = 0.70
MIN_LINES_FOR_HIGH: int = 10
LARGE_PR_LINES: int = 400
LARGE_PR_FILES: int = 15
COMPLEX_FUNCTION_CCN: int = 15

LOOKBACK: int = 180
WINDOW: int = 90
STEP: int = 90

# Keep historical "<!-- coderisk-ai -->" marker so existing PRs update in place instead of posting duplicates.
COMMENT_MARKER: str = "<!-- coderisk-ai -->"
HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass
class ChangedFile:
    """A changed source file between two git revisions with modified line ranges."""

    path: str
    old_path: str | None
    added_lines: int
    deleted_lines: int
    changed_ranges: list[tuple[int, int]] = field(default_factory=list)
    is_test: bool = False


@dataclass
class TouchedFunction:
    """A function at head_sha whose lines intersect a changed hunk in the PR."""

    name: str
    start_line: int
    end_line: int
    ccn: int
    flags: list[str] = field(default_factory=list)


@dataclass
class ScoredFile:
    """Risk assessment for a single changed source file in a pull request."""

    path: str
    old_path: str | None
    added_lines: int
    deleted_lines: int
    lines_changed: int
    percentile: float
    risk_level: str
    is_new_file: bool = False
    reasons: list[str] = field(default_factory=list)
    touched_functions: list[TouchedFunction] = field(default_factory=list)
    max_touched_ccn: int = 0


@dataclass
class PRResult:
    """Complete risk scoring and testing recommendation for a pull request."""

    base_sha: str
    head_sha: str
    model_name: str
    risk_level: str
    needs_extra_testing: bool
    triggers: list[str]
    total_files_changed: int
    total_lines_changed: int
    tests_changed: bool
    scorer_status: str
    files: list[ScoredFile]
    test_files_changed: list[str] = field(default_factory=list)
    scorer: str = SCORER
    pr_percentile: float | None = None
    unbeaten_baselines: list[str] = field(default_factory=lambda: list(UNBEATEN_BASELINES))


def is_test_file(path: str) -> bool:
    """Return True if path lives under test/ or tests/ or uses test_*.py / *_test.py naming."""
    posix = PurePosixPath(_normalize_repo_path(path))
    lower_dirs = {part.lower() for part in posix.parts[:-1]}
    if lower_dirs & {"test", "tests"}:
        return True
    name_lower = posix.name.lower()
    return name_lower.startswith("test_") or name_lower.endswith("_test.py")


def _run_git_bytes(args: list[str], cwd: Path) -> bytes:
    """Execute a git command with shell=False and return stdout bytes."""
    cmd = ["git", *args]
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            shell=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to execute {' '.join(cmd)} in {cwd}: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (exit {result.returncode}): {stderr}")

    return result.stdout


def _verify_commit(repo_path: Path, rev: str) -> str:
    """Verify that rev resolves to a valid commit object and return its 40-char SHA."""
    run_git(["cat-file", "-e", f"{rev}^{{commit}}"], cwd=repo_path)
    return run_git(["rev-parse", f"{rev}^{{commit}}"], cwd=repo_path)


def _diff_numstat(
    repo_path: Path,
    base_sha: str,
    head_sha: str,
) -> list[tuple[int, int, bool, str, str | None]]:
    """Run git diff --numstat -M -z --diff-filter=d base...head and parse entries."""
    raw = _run_git_bytes(
        [
            "-c",
            "core.quotepath=false",
            "diff",
            "--numstat",
            "-M",
            "-z",
            "--diff-filter=d",
            f"{base_sha}...{head_sha}",
        ],
        cwd=repo_path,
    )
    text = raw.decode("utf-8", errors="replace")
    return _parse_numstat_z_tokens(text)


def _diff_changed_ranges(
    repo_path: Path,
    base_sha: str,
    head_sha: str,
) -> dict[str, list[tuple[int, int]]]:
    """Parse `git diff -U0 -M --diff-filter=d base...head` into new-file line ranges per path."""
    raw = _run_git_bytes(
        [
            "-c",
            "core.quotepath=false",
            "diff",
            "-U0",
            "-M",
            "--diff-filter=d",
            f"{base_sha}...{head_sha}",
        ],
        cwd=repo_path,
    )
    text = raw.decode("utf-8", errors="replace")

    ranges_by_path: dict[str, list[tuple[int, int]]] = {}
    current_path: str | None = None
    in_header = True
    remaining_old = 0
    remaining_new = 0

    for raw_line in text.splitlines():
        if raw_line.startswith("diff --git "):
            in_header = True
            current_path = None
            remaining_old = 0
            remaining_new = 0
            continue

        # Inside an active hunk body, consume expected +/- lines before allowing headers again.
        if not in_header and (remaining_old > 0 or remaining_new > 0):
            if raw_line.startswith("+"):
                remaining_new = max(0, remaining_new - 1)
                continue
            if raw_line.startswith("-"):
                remaining_old = max(0, remaining_old - 1)
                continue
            if raw_line.startswith("\\"):
                continue

        if raw_line.startswith("@@"):
            match = HUNK_HEADER_RE.match(raw_line)
            if match and current_path is not None:
                start = int(match.group(1))
                count = int(match.group(2)) if match.group(2) is not None else 1
                # Count old lines as well so +/- diff body lines are tracked cleanly.
                old_match = re.match(r"^@@ -\d+(?:,(\d+))?", raw_line)
                remaining_old = int(old_match.group(1)) if (old_match and old_match.group(1) is not None) else 1
                remaining_new = count
                in_header = False
                if count > 0:
                    ranges_by_path.setdefault(current_path, []).append(
                        (start, start + count - 1)
                    )
            continue

        if raw_line.startswith("rename to "):
            current_path = _normalize_repo_path(raw_line[len("rename to "):].rstrip("\r\n"))
            in_header = True
            continue

        if raw_line.startswith("+++ b/"):
            current_path = _normalize_repo_path(raw_line[len("+++ b/"):].rstrip("\r\n"))
            in_header = True
            continue

        if raw_line.startswith("+++ /dev/null"):
            current_path = None
            in_header = True

    return ranges_by_path


def _collect_diff_files(
    repo_path: Path,
    base_sha: str,
    head_sha: str,
    extensions: tuple[str, ...] = (".py",),
) -> tuple[list[ChangedFile], list[str]]:
    """Collect changed source files and changed test files between base_sha and head_sha."""
    numstat_entries = _diff_numstat(repo_path, base_sha, head_sha)
    ranges_by_path = _diff_changed_ranges(repo_path, base_sha, head_sha)

    source_files: list[ChangedFile] = []
    test_files: list[str] = []

    for added, deleted, _is_binary, new_path, old_path in numstat_entries:
        normalized_new = _normalize_repo_path(new_path)
        if not normalized_new.endswith(extensions):
            continue

        if is_test_file(normalized_new):
            test_files.append(normalized_new)
            continue

        if not _is_included_source_file(normalized_new, extensions):
            continue

        source_files.append(
            ChangedFile(
                path=normalized_new,
                old_path=_normalize_repo_path(old_path) if old_path else None,
                added_lines=added,
                deleted_lines=deleted,
                changed_ranges=ranges_by_path.get(normalized_new, []),
                is_test=False,
            )
        )

    return source_files, sorted(set(test_files))


def changed_files(
    repo_path: Path,
    base_sha: str,
    head_sha: str,
    extensions: tuple[str, ...] = (".py",),
) -> list[ChangedFile]:
    """Return non-deleted, non-excluded source files modified between base_sha and head_sha."""
    source_files, _ = _collect_diff_files(repo_path, base_sha, head_sha, extensions=extensions)
    return source_files


def _intersect_touched_functions(
    file_path: str,
    source_code: str,
    changed_ranges: Sequence[tuple[int, int]],
) -> list[TouchedFunction]:
    """Run Lizard on head_sha code and return functions overlapping any changed range."""
    if not changed_ranges or not source_code:
        return []

    analysis = lizard.analyze_file.analyze_source_code(file_path, source_code)
    touched: list[TouchedFunction] = []
    for fn in analysis.function_list:
        fn_start = int(fn.start_line)
        fn_end = int(fn.end_line)
        overlaps = any(
            max(fn_start, r_start) <= min(fn_end, r_end)
            for r_start, r_end in changed_ranges
        )
        if overlaps:
            touched.append(
                TouchedFunction(
                    name=str(fn.name),
                    start_line=fn_start,
                    end_line=fn_end,
                    ccn=int(fn.cyclomatic_complexity),
                    flags=_function_flags(fn),
                )
            )
    touched.sort(key=lambda fn: (-fn.ccn, fn.start_line))
    return touched


def _percentile_band(percentile: float) -> str:
    """Map a 0..1 percentile rank into High / Medium / Low."""
    if percentile >= HIGH_PERCENTILE:
        return "High"
    if percentile >= MEDIUM_PERCENTILE:
        return "Medium"
    return "Low"


def classify_pr(
    files: Sequence[ScoredFile],
    total_lines_changed: int,
    tests_changed: bool,
) -> tuple[str, bool, list[str]]:
    """Classify overall PR risk level, testing recommendation, and human-readable triggers."""
    if not files:
        return "Low", False, []

    high_meaningful = [
        f for f in files if f.percentile >= HIGH_PERCENTILE and f.lines_changed >= MIN_LINES_FOR_HIGH
    ]
    high_small = [
        f for f in files if f.percentile >= HIGH_PERCENTILE and f.lines_changed < MIN_LINES_FOR_HIGH
    ]
    medium_files = [
        f for f in files if MEDIUM_PERCENTILE <= f.percentile < HIGH_PERCENTILE
    ]
    complex_funcs = [f for f in files if f.max_touched_ccn >= COMPLEX_FUNCTION_CCN]
    is_large_pr = total_lines_changed >= LARGE_PR_LINES or len(files) >= LARGE_PR_FILES

    triggers: list[str] = []
    if high_meaningful:
        names = ", ".join(_code_span(f.path) for f in high_meaningful[:3])
        triggers.append(
            f"Modifies high-risk file(s) (>= {int(HIGH_PERCENTILE * 100)}th percentile, >= {MIN_LINES_FOR_HIGH} lines): {names}"
        )
    if complex_funcs:
        names = ", ".join(
            f"{_code_span(f.path)} (CCN {f.max_touched_ccn})" for f in complex_funcs[:3]
        )
        triggers.append(
            f"Modifies complex function(s) (CCN >= {COMPLEX_FUNCTION_CCN}): {names}"
        )
    if is_large_pr:
        triggers.append(
            f"Large PR ({total_lines_changed} lines changed across {len(files)} file(s))"
        )
    if not high_meaningful and high_small:
        names = ", ".join(_code_span(f.path) for f in high_small[:3])
        triggers.append(
            f"Small edit (< {MIN_LINES_FOR_HIGH} lines) in high-risk file(s): {names}"
        )
    if not high_meaningful and not high_small and medium_files:
        names = ", ".join(_code_span(f.path) for f in medium_files[:3])
        triggers.append(
            f"Modifies medium-risk file(s) (>= {int(MEDIUM_PERCENTILE * 100)}th percentile): {names}"
        )

    if high_meaningful or complex_funcs:
        level = "High"
    elif is_large_pr or high_small or medium_files:
        level = "Medium"
    else:
        level = "Low"

    needs_extra_testing = (not tests_changed) and (level in {"High", "Medium"})
    if needs_extra_testing:
        triggers.append("No test files were modified in this PR")

    return level, needs_extra_testing, triggers


def score_changed_files(
    changed: Sequence[ChangedFile],
    model: Any,
    feature_names: list[str],
    scoring_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    reference_scores: np.ndarray | Sequence[float],
    functions_by_path: dict[str, list[TouchedFunction]],
    new_file_paths: set[str] | None = None,
) -> list[ScoredFile]:
    """Pure scoring core: compute percentiles, SHAP reasons, and touched functions without git/disk I/O."""
    if not changed or scoring_df.empty:
        return []

    ref_scores_arr = np.asarray(reference_scores, dtype=float)
    X = scoring_df[feature_names]
    probs = model.predict_proba(X)[:, 1]
    shap_exp = compute_shap(model, X)
    shap_vals = np.asarray(shap_exp.values, dtype=float)

    row_index_by_path: dict[str, int] = {
        str(row["file_path"]): pos for pos, (_, row) in enumerate(scoring_df.iterrows())
    }
    new_paths = new_file_paths or set()
    scored: list[ScoredFile] = []

    for cf in changed:
        idx = row_index_by_path.get(cf.path)
        if idx is None:
            continue

        score = float(probs[idx])
        if len(ref_scores_arr) == 0:
            percentile = 1.0
        else:
            percentile = float(np.mean(ref_scores_arr <= score))

        reasons = explain_file(
            shap_vals[idx],
            scoring_df.iloc[idx],
            feature_names,
            reference_df,
            k=3,
        )
        inc_texts = [r.text for r in reasons if r.direction == "increases"][:3]
        if not inc_texts and reasons:
            inc_texts = [reasons[0].text]

        touched = functions_by_path.get(cf.path, [])
        max_ccn = max((fn.ccn for fn in touched), default=0)
        lines_changed = int(cf.added_lines + cf.deleted_lines)

        scored.append(
            ScoredFile(
                path=cf.path,
                old_path=cf.old_path,
                added_lines=cf.added_lines,
                deleted_lines=cf.deleted_lines,
                lines_changed=lines_changed,
                percentile=round(percentile, 4),
                risk_level=_percentile_band(percentile),
                is_new_file=cf.path in new_paths,
                reasons=inc_texts,
                touched_functions=touched,
                max_touched_ccn=max_ccn,
            )
        )

    scored.sort(key=lambda item: (-item.percentile, -item.lines_changed, item.path))
    return scored


def _build_new_file_row(
    repo_path: Path,
    head_sha: str,
    file_path: str,
    feature_names: list[str],
    columns: Sequence[str],
) -> tuple[dict[str, Any] | None, str]:
    """Construct a zero-history feature row for a PR-added file from its head_sha content."""
    code = run_git(["show", f"{head_sha}:{file_path}"], cwd=repo_path)
    comp = compute_complexity_metrics(file_path, code)
    if is_generated_data(file_path, int(comp["nloc"]), int(comp["n_functions"])):
        return None, code

    row: dict[str, Any] = {col: 0.0 for col in columns}
    for key, val in comp.items():
        if key == "file_path":
            continue
        if key in row or key in feature_names:
            row[key] = float("nan") if val is None else float(val)

    for col in HISTORY_COLUMNS + PRIOR_BUGFIX_COLUMNS:
        if col != "file_path" and col in row:
            row[col] = 0.0
    if "days_since_last_change" in row:
        row["days_since_last_change"] = float(LOOKBACK)
    if "days_since_last_bugfix" in row:
        row["days_since_last_bugfix"] = float(LOOKBACK)
    if "file_age_days" in row:
        row["file_age_days"] = 0.0
    row["file_path"] = file_path
    return row, code


def _load_reference_scores(
    model: Any,
    feature_names: list[str],
    base_df: pd.DataFrame,
    model_name: str,
    reports_dir: Path,
) -> np.ndarray:
    """Load saved per-file reference scores from ranking.json, or score base_df directly."""
    ranking_path = reports_dir / f"{model_name}_ranking.json"
    if ranking_path.is_file():
        try:
            payload = json.loads(ranking_path.read_text(encoding="utf-8"))
            scores = [float(item["risk_score"]) for item in payload if "risk_score" in item]
            if scores:
                return np.asarray(scores, dtype=float)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Could not read %s (%s); scoring base snapshot instead.", ranking_path, exc)

    if base_df.empty:
        return np.array([], dtype=float)
    return np.asarray(model.predict_proba(base_df[feature_names])[:, 1], dtype=float)


def load_jit_model(
    model_name: str,
    models_dir: Path = Path("data/models"),
) -> tuple[Any, dict[str, Any], np.ndarray] | None:
    """Load commit-level JIT XGBoost model, metadata, and reference score distribution."""
    jit_path = models_dir / f"{model_name}_jit.json"
    meta_path = models_dir / f"{model_name}_jit_meta.json"
    if not jit_path.is_file() or not meta_path.is_file():
        return None

    jit_model = XGBClassifier()
    jit_model.load_model(str(jit_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    ref_path = models_dir / f"{model_name}_jit_ref.json"
    if ref_path.is_file():
        ref_payload = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_scores = ref_payload.get("reference_scores", [])
    else:
        ref_scores = meta.get("reference_scores", [])

    return jit_model, meta, np.asarray(ref_scores, dtype=float)


def _pr_dir_entropy(file_paths: Sequence[str]) -> float:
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


def _extract_head_commit_meta(
    repo_path: Path,
    head_sha: str,
    fallback_dt: datetime,
) -> tuple[str, datetime, int]:
    """Read (author_id, commit_dt_utc, is_bug_fix_commit) from head_sha."""
    try:
        raw = run_git(
            ["show", "-s", "--format=%an%x1f%ae%x1f%aI%x1f%s%x1f%b", head_sha],
            cwd=repo_path,
        )
        parts = raw.split("\x1f", 4)
        an = parts[0].strip() if len(parts) > 0 else ""
        ae = parts[1].strip() if len(parts) > 1 else ""
        a_iso = parts[2].strip() if len(parts) > 2 else ""
        subj = parts[3].strip() if len(parts) > 3 else ""
        body = parts[4].strip() if len(parts) > 4 else ""
        author_id = ae or an
        if a_iso:
            dt = pd.Timestamp(a_iso).tz_convert("UTC").to_pydatetime() if pd.Timestamp(a_iso).tzinfo else pd.Timestamp(a_iso).tz_localize("UTC").to_pydatetime()
        else:
            dt = fallback_dt
        return author_id, dt, int(is_bug_fix(subj, body))
    except Exception:
        return "", fallback_dt, 0


def _build_pr_jit_features(
    repo_path: Path,
    head_sha: str,
    base_cutoff: datetime,
    commits_df: pd.DataFrame,
    kept_changed: Sequence[ChangedFile],
    scoring_df: pd.DataFrame,
    file_probs: np.ndarray,
) -> dict[str, float]:
    """Assemble the 15 JIT commit features strictly from pre-base history and PR diff."""
    paths = [cf.path for cf in kept_changed]
    lines_added = int(sum(cf.added_lines for cf in kept_changed))
    lines_deleted = int(sum(cf.deleted_lines for cf in kept_changed))
    n_files = int(len(kept_changed))
    n_dirs = int(len({PurePosixPath(p).parent.as_posix() for p in paths}))
    dir_ent = _pr_dir_entropy(paths)

    if "nloc" in scoring_df.columns and not scoring_df["nloc"].dropna().empty:
        max_nloc = float(scoring_df["nloc"].fillna(0.0).max())
    else:
        max_nloc = 0.0
    if "max_ccn" in scoring_df.columns and not scoring_df["max_ccn"].dropna().empty:
        max_ccn = float(scoring_df["max_ccn"].dropna().max())
    else:
        max_ccn = float("nan")

    if "prior_bugfixes" in scoring_df.columns:
        touched_bf = int(scoring_df["prior_bugfixes"].fillna(0.0).sum())
    else:
        touched_bf = 0

    author_id, head_dt, is_bf_commit = _extract_head_commit_meta(
        repo_path=repo_path,
        head_sha=head_sha,
        fallback_dt=base_cutoff,
    )

    author_prior = 0
    author_90d = 0
    days_last_author = float(LOOKBACK)
    if author_id and not commits_df.empty:
        c_dates = pd.to_datetime(commits_df["commit_date"], utc=True)
        pre_mask = c_dates < pd.Timestamp(base_cutoff)
        if "is_mass_commit" in commits_df.columns:
            pre_mask = pre_mask & (~commits_df["is_mass_commit"].astype(bool))
        a_emails = commits_df["author_email"].fillna("").astype(str).str.strip()
        a_names = commits_df["author"].fillna("").astype(str).str.strip()
        a_ids = a_emails.where(a_emails != "", a_names)
        author_commits = commits_df.loc[pre_mask & (a_ids == author_id), ["commit_hash", "commit_date"]].drop_duplicates("commit_hash")
        if not author_commits.empty:
            author_prior = int(len(author_commits))
            ac_dates = pd.to_datetime(author_commits["commit_date"], utc=True)
            cutoff_90d = pd.Timestamp(base_cutoff) - pd.Timedelta(days=90)
            recent_dates = ac_dates[ac_dates >= cutoff_90d]
            author_90d = int(len(recent_dates))
            if not recent_dates.empty:
                days_last_author = max(
                    0.0,
                    float((pd.Timestamp(base_cutoff) - recent_dates.max()).total_seconds() / 86400.0),
                )

    f_max = float(np.max(file_probs)) if len(file_probs) > 0 else 0.0
    f_mean = float(np.mean(file_probs)) if len(file_probs) > 0 else 0.0
    return {
        "lines_added": float(lines_added),
        "lines_deleted": float(lines_deleted),
        "n_files": float(n_files),
        "n_dirs": float(n_dirs),
        "dir_entropy": float(dir_ent),
        "max_file_nloc": float(max_nloc),
        "max_file_ccn": float(max_ccn),
        "author_prior_commits": float(author_prior),
        "author_commits_90d": float(author_90d),
        "days_since_author_last_commit": float(days_last_author),
        "touched_files_prior_bugfixes": float(touched_bf),
        "file_model_max": float(f_max),
        "file_model_mean": float(f_mean),
        "hour_of_day_utc": float(head_dt.astimezone(timezone.utc).hour),
        "is_bug_fix_commit": float(is_bf_commit),
    }


def score_pr_with_jit(
    jit_model: Any,
    jit_features: list[str],
    pr_features_row: dict[str, float],
    reference_scores: np.ndarray | Sequence[float],
    tests_changed: bool,
    scored_files: Sequence[ScoredFile] = (),
) -> tuple[float, str, bool, list[str]]:
    """Score PR via commit-level JIT model and classify level/testing from its score percentile."""
    x_row = pd.DataFrame([pr_features_row])[jit_features]
    pr_score = float(jit_model.predict_proba(x_row)[:, 1][0])
    ref_arr = np.asarray(reference_scores, dtype=float)
    if len(ref_arr) == 0:
        pr_pct = 0.5
    else:
        pr_pct = float(np.mean(ref_arr <= pr_score))

    level = _percentile_band(pr_pct)
    complex_fns = sorted(
        [fn for f in scored_files for fn in f.touched_functions if fn.ccn > COMPLEX_FUNCTION_CCN],
        key=lambda fn: (-fn.ccn, fn.start_line, fn.name),
    )
    needs_extra_testing = (
        level == "High"
        or (level == "Medium" and not tests_changed)
        or bool(complex_fns)
    )
    triggers = [
        f"JIT commit-level risk score at {_format_percentile(pr_pct)} percentile of repository history ({level} band)"
    ]
    for fn in complex_fns:
        safe_name = re.sub(r"[\r\n]+", " ", fn.name).replace("`", "'")[:120]
        triggers.append(
            f"touched function {safe_name} has cyclomatic complexity {fn.ccn}"
        )
    if needs_extra_testing and not tests_changed:
        triggers.append("no test files changed in this PR")
    return round(pr_pct, 4), level, needs_extra_testing, triggers


def score_pull_request(
    repo_path: Path,
    base_sha: str,
    head_sha: str,
    model_name: str,
    models_dir: Path = Path("data/models"),
    reports_dir: Path = Path("data/reports"),
    cache_dir: Path | None = None,
    scorer: str = SCORER,
) -> PRResult:
    """Score changed files and overall PR risk between base_sha and head_sha."""
    resolved_base = _verify_commit(repo_path, base_sha)
    resolved_head = _verify_commit(repo_path, head_sha)

    changed, test_files = _collect_diff_files(repo_path, resolved_base, resolved_head)
    tests_changed = bool(test_files)

    if not changed:
        return PRResult(
            base_sha=resolved_base,
            head_sha=resolved_head,
            model_name=model_name,
            risk_level="Low",
            needs_extra_testing=False,
            triggers=[],
            total_files_changed=0,
            total_lines_changed=0,
            tests_changed=tests_changed,
            scorer_status=SCORER_STATUS,
            files=[],
            test_files_changed=test_files,
            scorer=scorer,
            pr_percentile=None,
            unbeaten_baselines=list(UNBEATEN_BASELINES) if SCORER_STATUS == "partially validated" else [],
        )

    model, meta = load_model(model_name, models_dir=models_dir)
    feature_names = list(meta["features"])

    ct_raw = run_git(["show", "-s", "--format=%ct", resolved_base], cwd=repo_path)
    base_cutoff = datetime.fromtimestamp(int(ct_raw), tz=timezone.utc) + timedelta(seconds=1)

    lizard_db = (
        cache_dir / f"{repo_path.name}_lizard_pr.sqlite"
        if cache_dir is not None
        else None
    )
    commits_df = build_commit_table(repo_path=repo_path, cache_dir=cache_dir, ref=resolved_base)
    raw_base_df, _ = build_feature_table_from_commits(
        repo_path=repo_path,
        commits_df=commits_df,
        cutoff=base_cutoff,
        lookback_days=LOOKBACK,
        lizard_db_path=lizard_db,
        snapshot_hash=resolved_base,
    )
    base_df = drop_generated(raw_base_df).reset_index(drop=True)
    if base_df.empty:
        raise RuntimeError(f"No non-generated base files remain at {resolved_base[:8]} in {repo_path}")

    reference_scores = _load_reference_scores(
        model=model,
        feature_names=feature_names,
        base_df=base_df,
        model_name=model_name,
        reports_dir=reports_dir,
    )

    base_by_path: dict[str, dict[str, Any]] = {
        str(row["file_path"]): row.to_dict() for _, row in base_df.iterrows()
    }
    scoring_rows: list[dict[str, Any]] = []
    functions_by_path: dict[str, list[TouchedFunction]] = {}
    new_file_paths: set[str] = set()
    kept_changed: list[ChangedFile] = []

    for cf in changed:
        base_row = base_by_path.get(cf.path)
        if base_row is None and cf.old_path:
            base_row = base_by_path.get(cf.old_path)

        try:
            head_code = run_git(["show", f"{resolved_head}:{cf.path}"], cwd=repo_path)
        except RuntimeError:
            head_code = ""

        if base_row is not None:
            row_copy = dict(base_row)
            row_copy["file_path"] = cf.path
            scoring_rows.append(row_copy)
        else:
            new_row, _ = _build_new_file_row(
                repo_path=repo_path,
                head_sha=resolved_head,
                file_path=cf.path,
                feature_names=feature_names,
                columns=base_df.columns,
            )
            if new_row is None:
                continue
            new_file_paths.add(cf.path)
            scoring_rows.append(new_row)

        kept_changed.append(cf)
        functions_by_path[cf.path] = _intersect_touched_functions(
            cf.path,
            head_code,
            cf.changed_ranges,
        )

    if not kept_changed:
        return PRResult(
            base_sha=resolved_base,
            head_sha=resolved_head,
            model_name=model_name,
            risk_level="Low",
            needs_extra_testing=False,
            triggers=[],
            total_files_changed=0,
            total_lines_changed=0,
            tests_changed=tests_changed,
            scorer_status=SCORER_STATUS,
            files=[],
            test_files_changed=test_files,
            scorer=scorer,
            pr_percentile=None,
            unbeaten_baselines=list(UNBEATEN_BASELINES) if SCORER_STATUS == "partially validated" else [],
        )

    scoring_df = pd.DataFrame(scoring_rows)
    for col in feature_names:
        if col in scoring_df.columns:
            scoring_df[col] = pd.to_numeric(scoring_df[col], errors="coerce").astype(float)

    file_probs = np.asarray(model.predict_proba(scoring_df[feature_names])[:, 1], dtype=float)
    scored_files = score_changed_files(
        changed=kept_changed,
        model=model,
        feature_names=feature_names,
        scoring_df=scoring_df,
        reference_df=base_df,
        reference_scores=reference_scores,
        functions_by_path=functions_by_path,
        new_file_paths=new_file_paths,
    )

    total_lines_changed = sum(f.lines_changed for f in scored_files)
    jit_bundle = load_jit_model(model_name, models_dir=models_dir) if scorer == "jit" else None
    if scorer == "jit" and jit_bundle is not None:
        jit_model, jit_meta, jit_ref_scores = jit_bundle
        jit_features = list(jit_meta.get("features") or JIT_FEATURE_ORDER)
        pr_jit_row = _build_pr_jit_features(
            repo_path=repo_path,
            head_sha=resolved_head,
            base_cutoff=base_cutoff,
            commits_df=commits_df,
            kept_changed=kept_changed,
            scoring_df=scoring_df,
            file_probs=file_probs,
        )
        pr_pct, level, needs_extra_testing, triggers = score_pr_with_jit(
            jit_model=jit_model,
            jit_features=jit_features,
            pr_features_row=pr_jit_row,
            reference_scores=jit_ref_scores,
            tests_changed=tests_changed,
            scored_files=scored_files,
        )
        actual_scorer = "jit"
        actual_status = SCORER_STATUS if SCORER == "jit" else "heuristic"
        actual_unbeaten = list(UNBEATEN_BASELINES) if actual_status == "partially validated" else []
    else:
        if scorer == "jit":
            logger.warning(
                "JIT artifacts missing for %s in %s; falling back to phase8 file-level triage.",
                model_name,
                models_dir,
            )
        level, needs_extra_testing, triggers = classify_pr(
            scored_files,
            total_lines_changed=total_lines_changed,
            tests_changed=tests_changed,
        )
        pr_pct = None
        actual_scorer = "phase8"
        actual_status = "partially validated"
        actual_unbeaten = [
            "max_file_nloc",
            "max_file_ccn",
            "touched_files_prior_bugfixes",
            "churn_touched_files_90d",
        ]

    return PRResult(
        base_sha=resolved_base,
        head_sha=resolved_head,
        model_name=model_name,
        risk_level=level,
        needs_extra_testing=needs_extra_testing,
        triggers=triggers,
        total_files_changed=len(scored_files),
        total_lines_changed=total_lines_changed,
        tests_changed=tests_changed,
        scorer_status=actual_status,
        files=scored_files,
        test_files_changed=test_files,
        scorer=actual_scorer,
        pr_percentile=pr_pct,
        unbeaten_baselines=actual_unbeaten,
    )


def _format_percentile(percentile: float) -> str:
    """Format a 0..1 percentile as a whole ordinal string like 94th."""
    pct = int(round(percentile * 100.0))
    if 11 <= (pct % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(pct % 10, "th")
    return f"{pct}{suffix}"


def _sanitize_code_text(text: str, max_len: int = 120) -> str:
    """Replace backticks, collapse newlines, and truncate untrusted names for code spans."""
    cleaned = text.replace("`", "'")
    cleaned = re.sub(r"[\r\n]+", " ", cleaned)
    return cleaned[:max_len]


def _code_span(text: str, max_len: int = 120) -> str:
    """Wrap sanitized untrusted text inside a Markdown inline code span."""
    return f"`{_sanitize_code_text(text, max_len=max_len)}`"


def _status_footer(
    status: str,
    scorer: str = SCORER,
    unbeaten_baselines: Sequence[str] = UNBEATEN_BASELINES,
) -> list[str]:
    """Return footer lines matching scorer_status plus the mandatory Amendment A1 disclosure."""
    if status == "validated":
        status_line = (
            f"Status: validated — Validated in a retrospective backtest; "
            f"see docs/results_pr_backtest_v2.md. (scorer: {scorer})"
        )
    elif status == "partially validated":
        unbeaten_str = ", ".join(unbeaten_baselines) if unbeaten_baselines else "unspecified baselines"
        status_line = (
            f"Status: partially validated — Beat size and file count baselines; "
            f"did not beat: {unbeaten_str} (scorer: {scorer}); see docs/results_pr_backtest_v2.md."
        )
    else:
        status_line = (
            "Status: heuristic — rule-based triage heuristic on top of file-level scores; "
            "not validated against size."
        )
    return [
        status_line,
        "Backtest outcome: a later bug fix touching the same files within 90 days. Level cut-offs are heuristic.",
    ]


def render_comment(result: PRResult) -> str:
    """Render PRResult as a markdown PR comment with marker, percentiles only, and disclaimers."""
    lines: list[str] = [
        COMMENT_MARKER,
        f"## GitRisk — {result.risk_level} Risk",
        "",
    ]

    if result.total_files_changed == 0:
        lines.append("No eligible Python source files were modified in this pull request.")
        lines.extend(
            [
                "",
                "---",
                "Scores are relative to this repository's history. This is advice, not a verdict.",
                *_status_footer(
                    result.scorer_status,
                    scorer=result.scorer,
                    unbeaten_baselines=result.unbeaten_baselines,
                ),
            ]
        )
        return "\n".join(lines)

    testing_verdict = (
        "**Needs extra testing**" if result.needs_extra_testing else "No extra testing flag"
    )
    tests_label = "Yes" if result.tests_changed else "No"
    pct_label = (
        f" | **PR risk percentile ({result.scorer}):** {_format_percentile(result.pr_percentile)}"
        if result.pr_percentile is not None
        else f" | **Scorer:** {result.scorer}"
    )
    lines.append(
        f"**Verdict:** {testing_verdict} | "
        f"**Source files:** {result.total_files_changed} | "
        f"**Lines changed:** {result.total_lines_changed} | "
        f"**Tests modified:** {tests_label}"
        f"{pct_label}"
    )

    if result.triggers:
        lines.extend(["", "### Triggers"])
        for trigger in result.triggers:
            safe_trigger = re.sub(r"[\r\n]+", " ", trigger)
            lines.append(f"- {safe_trigger}")

    lines.extend(
        [
            "",
            "### Changed Source Files",
            "",
            "| File | Changes | Repo Percentile | Risk Level |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for item in result.files:
        pct_text = _format_percentile(item.percentile)
        new_badge = " *(new)*" if item.is_new_file else ""
        lines.append(
            f"| {_code_span(item.path)}{new_badge} | +{item.added_lines} / -{item.deleted_lines} | "
            f"{pct_text} | **{item.risk_level}** |"
        )

    explained = [f for f in result.files if f.risk_level in {"High", "Medium"} or f.reasons]
    if explained:
        lines.extend(["", "### Risk Drivers"])
        for item in explained[:5]:
            if item.reasons:
                reasons_str = "; ".join(item.reasons)
                lines.append(f"- {_code_span(item.path)} ({item.risk_level}): {reasons_str}")

    touched_entries = [(f.path, fn) for f in result.files for fn in f.touched_functions]
    if touched_entries:
        lines.extend(["", "### Touched Functions"])
        for file_path, fn in touched_entries[:10]:
            flag_str = f" [{', '.join(fn.flags)}]" if fn.flags else ""
            lines.append(
                f"- {_code_span(file_path)} (lines {fn.start_line}-{fn.end_line}) "
                f"{_code_span(fn.name)} (CCN {fn.ccn}){flag_str}"
            )

    lines.extend(
        [
            "",
            "---",
            "Scores are relative to this repository's history. This is advice, not a verdict.",
            *_status_footer(
                result.scorer_status,
                scorer=result.scorer,
                unbeaten_baselines=result.unbeaten_baselines,
            ),
        ]
    )
    return "\n".join(lines)


def train_jit_model_at_base(
    repo_path: Path,
    base_sha: str,
    model_name: str,
    models_dir: Path = Path("data/models"),
    cache_dir: Path | None = Path("data/features/cache"),
    commits_df: pd.DataFrame | None = None,
    dataset_df: pd.DataFrame | None = None,
) -> Path | None:
    """Train and save the commit-level JIT model + reference distribution using ONLY commits reachable from base_sha."""
    from backend.ml.backtest import JIT_FEATURES, build_commit_eval_data

    resolved_base = _verify_commit(repo_path, base_sha)
    if commits_df is None:
        commits_df = build_commit_table(repo_path=repo_path, cache_dir=cache_dir, ref=resolved_base)
    if dataset_df is None:
        first_date, last_date = get_commit_date_range(repo_path, ref=resolved_base)
        cutoffs = make_cutoffs(
            first_date=first_date,
            last_date=last_date,
            lookback_days=LOOKBACK,
            window_days=WINDOW,
            step_days=STEP,
        )
        if not cutoffs:
            return None
        dataset_df = build_dataset(
            repo_path=repo_path,
            cutoffs=cutoffs,
            lookback_days=LOOKBACK,
            window_days=WINDOW,
            cache_dir=cache_dir,
            ref=resolved_base,
        )
        dataset_df = drop_generated(dataset_df)

    lizard_db = (
        cache_dir / f"{repo_path.name}_lizard_pr.sqlite"
        if cache_dir is not None
        else None
    )
    n_cutoffs = int(dataset_df["cutoff"].nunique()) if not dataset_df.empty else 0
    min_wf = min(8, max(2, n_cutoffs // 2)) if n_cutoffs >= 3 else 1
    all_commits_df, eval_df, _ = build_commit_eval_data(
        repo_name=model_name,
        repo_path=repo_path,
        commits_df=commits_df,
        dataset_df=dataset_df,
        lizard_db_path=lizard_db,
        min_train_cutoffs=min_wf,
        include_phase8=False,
    )
    if all_commits_df.empty or len(all_commits_df) < 10 or all_commits_df["y"].nunique() < 2:
        logger.warning(
            "Skipping JIT model training for %s at %s (rows=%d).",
            model_name,
            resolved_base[:8],
            len(all_commits_df),
        )
        return None

    train_jit = all_commits_df.copy()
    train_jit["label"] = train_jit["y"].astype(int)
    jit_model = fit_xgb(train_jit, variant="xgboost_small", feature_names=JIT_FEATURES)

    if not eval_df.empty and "score_jit" in eval_df.columns:
        ref_scores = np.nan_to_num(eval_df["score_jit"].to_numpy(dtype=float), nan=0.0)
    else:
        ref_scores = np.asarray(jit_model.predict_proba(train_jit[JIT_FEATURES])[:, 1], dtype=float)
    sorted_ref = sorted(float(s) for s in ref_scores)
    p70 = float(np.percentile(sorted_ref, 70.0)) if sorted_ref else 0.0
    p90 = float(np.percentile(sorted_ref, 90.0)) if sorted_ref else 0.0

    models_dir.mkdir(parents=True, exist_ok=True)
    jit_model_path = models_dir / f"{model_name}_jit.json"
    jit_meta_path = models_dir / f"{model_name}_jit_meta.json"
    jit_ref_path = models_dir / f"{model_name}_jit_ref.json"

    jit_model.save_model(str(jit_model_path))
    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta_payload = _clean_json_value(
        {
            "name": f"{model_name}_jit",
            "scorer": "jit",
            "model_variant": "xgboost_small",
            "features": list(JIT_FEATURES),
            "base_sha": resolved_base,
            "trained_at": trained_at,
            "n_rows": int(len(train_jit)),
            "n_positives": int(train_jit["y"].sum()),
            "p70": p70,
            "p90": p90,
            "reference_scores": sorted_ref,
        }
    )
    jit_meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    ref_payload = _clean_json_value(
        {
            "repo": model_name,
            "scorer": "jit",
            "n_commits": len(sorted_ref),
            "p70": p70,
            "p90": p90,
            "reference_scores": sorted_ref,
        }
    )
    jit_ref_path.write_text(json.dumps(ref_payload, indent=2), encoding="utf-8")
    return jit_model_path


def train_model_at_base(
    repo_path: Path,
    base_sha: str,
    model_name: str,
    models_dir: Path = Path("data/models"),
    cache_dir: Path | None = Path("data/features/cache"),
) -> Path:
    """Train per-repo xgboost_small strictly on commits reachable from base_sha."""
    from backend.api.services import MIN_CUTOFFS, MIN_POSITIVE_ROWS, _train_repo_model

    first_date, last_date = get_commit_date_range(repo_path, ref=base_sha)
    cutoffs = make_cutoffs(
        first_date=first_date,
        last_date=last_date,
        lookback_days=LOOKBACK,
        window_days=WINDOW,
        step_days=STEP,
    )
    if not cutoffs:
        raise RuntimeError(
            f"Not enough history on {base_sha[:8]} to generate cutoffs (lookback={LOOKBACK}, window={WINDOW})."
        )

    dataset_df = build_dataset(
        repo_path=repo_path,
        cutoffs=cutoffs,
        lookback_days=LOOKBACK,
        window_days=WINDOW,
        cache_dir=cache_dir,
        ref=base_sha,
    )
    dataset_df = drop_generated(dataset_df)
    n_cutoffs = int(dataset_df["cutoff"].nunique()) if not dataset_df.empty else 0
    n_pos = int(dataset_df["label"].sum()) if not dataset_df.empty else 0

    if n_cutoffs >= MIN_CUTOFFS and n_pos >= MIN_POSITIVE_ROWS:
        try:
            _train_repo_model(dataset_df, model_name=model_name, models_dir=models_dir)
            train_jit_model_at_base(
                repo_path=repo_path,
                base_sha=base_sha,
                model_name=model_name,
                models_dir=models_dir,
                cache_dir=cache_dir,
                dataset_df=dataset_df,
            )
            return models_dir / f"{model_name}.json"
        except ValueError as exc:
            logger.warning("Full walk-forward/holdout split fell back to direct fit (%s).", exc)

    active_features = resolve_active_features("file_age_days")
    model = fit_xgb(
        dataset_df,
        variant="xgboost_small",
        feature_names=active_features,
    )
    empty_df = pd.DataFrame()
    model_path, _ = save_model_artifacts(
        model=model,
        df=dataset_df,
        holdout_df=empty_df,
        wf_summary=empty_df,
        wf_support={},
        model_dir=models_dir,
        name=model_name,
        model_variant="xgboost_small",
        feature_names=active_features,
    )
    train_jit_model_at_base(
        repo_path=repo_path,
        base_sha=base_sha,
        model_name=model_name,
        models_dir=models_dir,
        cache_dir=cache_dir,
        dataset_df=dataset_df,
    )
    return model_path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for pull-request risk scoring."""
    parser = argparse.ArgumentParser(
        description="Score defect risk for changed files in a pull request."
    )
    parser.add_argument("--repo", type=Path, required=True, help="Path to local git repository.")
    parser.add_argument("--base", required=True, help="Base commit SHA.")
    parser.add_argument("--head", required=True, help="Head commit SHA.")
    parser.add_argument("--model", required=True, help="Saved model name under data/models/.")
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("data/models"),
        help="Directory storing saved model JSON and metadata (default: data/models).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("data/reports"),
        help="Directory storing saved repo ranking JSONs (default: data/reports).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/features/cache"),
        help="Cache directory for commit tables and Lizard blobs.",
    )
    parser.add_argument(
        "--train-if-missing",
        action="store_true",
        help="Train a model on commits reachable from --base if --model does not exist yet.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m backend.pipeline.pr_risk`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    model_file = args.models_dir / f"{args.model}.json"
    jit_file = args.models_dir / f"{args.model}_jit.json"
    if not model_file.is_file():
        if not args.train_if_missing:
            print(f"Model not found: {model_file}", file=sys.stderr)
            return 1
        train_model_at_base(
            repo_path=args.repo,
            base_sha=args.base,
            model_name=args.model,
            models_dir=args.models_dir,
            cache_dir=args.cache_dir,
        )
    elif SCORER == "jit" and not jit_file.is_file() and args.train_if_missing:
        train_jit_model_at_base(
            repo_path=args.repo,
            base_sha=args.base,
            model_name=args.model,
            models_dir=args.models_dir,
            cache_dir=args.cache_dir,
        )

    result = score_pull_request(
        repo_path=args.repo,
        base_sha=args.base,
        head_sha=args.head,
        model_name=args.model,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        cache_dir=args.cache_dir,
    )
    if args.format == "json":
        print(json.dumps(asdict(result), indent=2))
    else:
        print(render_comment(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
