from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import random
import re
import subprocess

import pandas as pd
from pydriller import ModificationType, Repository

from backend.pipeline.features import (
    MAX_FILES_PER_COMMIT,
    _ensure_utc,
    _is_included_source_file,
    _normalize_repo_path,
)
from backend.pipeline.ingest import run_git

logger = logging.getLogger(__name__)
logging.getLogger("pydriller").setLevel(logging.WARNING)

# Editable keyword patterns used to classify commit messages as bug fixes.
# BUG_PATTERN checks the first 3 lines; EXCLUDE_PATTERN checks line 1 and wins on ties.
BUG_PATTERN: re.Pattern[str] = re.compile(
    r"\b(fix(e[sd])?|bugs?|defects?|crash(es)?|regressions?|hotfix(es)?|errors?|exceptions?|failures?)\b"
    r"|\b(fix(es)?|close[sd]?|resolve[sd]?)\s+#\d+",
    re.IGNORECASE,
)

EXCLUDE_PATTERN: re.Pattern[str] = re.compile(
    r"\b(typos?|docs?|documentation|readme|lint|flake8|black|isort|format(ting)?"
    r"|style|changelog|release|bump|version|dependabot|dependenc\w+|ci|pre-commit"
    r"|badges?|grammar|spelling|wording|docstrings?|pep-?8|gitignore)\b"
    r"|^\s*(revert\b|history\s*:)",
    re.IGNORECASE,
)

ISSUE_LINK: re.Pattern[str] = re.compile(
    r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\b\s*:?\s+"
    r"(?:(?:[\w.-]+/[\w.-]+)?(?:#|gh-)\d+|https?://github\.com/\S+/issues/\d+)",
    re.IGNORECASE,
)

LABEL_COLUMNS: list[str] = ["file_path", "label", "n_bugfix_commits", "label_strict"]

REPO_FOLDER_ALIASES: dict[str, str] = {
    "click": "pallets__click",
    "flask": "pallets__flask",
    "httpx": "encode__httpx",
    "jinja": "pallets__jinja",
    "requests": "psf__requests",
    "rich": "Textualize__rich",
    "scrapy": "scrapy__scrapy",
}


def classify_message(message: str) -> tuple[bool, str]:
    """Classify a commit message as bug fix vs not, returning (decision, reason)."""
    if not message:
        return False, "empty message"
    lines = message.strip().splitlines()
    if not lines:
        return False, "empty message"

    first = lines[0]
    head = "\n".join(lines[:3])
    # Exclusion applies only to the subject line so body mentions do not hide
    # genuine fixes, while subject-line maintenance/revert commits are excluded.
    excl = EXCLUDE_PATTERN.search(first)
    if excl:
        return False, f"excluded by '{excl.group(0).strip()}'"

    bug = BUG_PATTERN.search(head)
    if bug:
        return True, f"matched '{bug.group(0)}'"
    return False, "no bug keyword"


def is_bug_fix(message: str) -> bool:
    """Return True when the commit message looks like a bug fix rather than maintenance."""
    return classify_message(message)[0]


def match_issue_link(message: str) -> str | None:
    """Return the matched issue-link phrase when message is a strict issue-linked bug fix."""
    if not is_bug_fix(message):
        return None
    match = ISSUE_LINK.search(message or "")
    return match.group(0).strip() if match else None


def is_issue_linked(message: str) -> bool:
    """Return True when broad is_bug_fix holds AND whole message links an issue."""
    return match_issue_link(message) is not None


def label_files(
    repo_path: Path,
    window_start: datetime,
    window_end: datetime,
    extensions: tuple[str, ...] = (".py",),
) -> pd.DataFrame:
    """Count bug-fix commits per touched source file in [window_start, window_end)."""
    start_utc = _ensure_utc(window_start)
    end_utc = _ensure_utc(window_end)
    if end_utc <= start_utc:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    bugfix_counts: dict[str, int] = defaultdict(int)
    strict_counts: dict[str, int] = defaultdict(int)
    skipped_mass_commits = 0

    for commit in Repository(
        str(repo_path),
        since=start_utc,
        to=end_utc - timedelta(seconds=1),
        only_no_merge=True,
    ).traverse_commits():
        commit_dt = commit.committer_date
        if commit_dt.tzinfo is None:
            commit_dt = commit_dt.replace(tzinfo=timezone.utc)
        else:
            commit_dt = commit_dt.astimezone(timezone.utc)

        # Defense-in-depth window guard matching [window_start, window_end).
        if commit_dt < start_utc or commit_dt >= end_utc:
            continue

        if not is_bug_fix(commit.msg):
            continue

        # Check commit.modified_files after is_bug_fix because PyDriller parses git diffs
        # lazily on first access; this avoids diffing non-bugfix commits.
        if len(commit.modified_files) > MAX_FILES_PER_COMMIT:
            skipped_mass_commits += 1
            continue

        # Track unique files touched by this commit so a rename does not double-count
        # if old_path and new_path somehow resolve identically.
        strict_commit = is_issue_linked(commit.msg)
        touched_paths: set[str] = set()
        for mf in commit.modified_files:
            old_path = _normalize_repo_path(mf.old_path) if mf.old_path else None
            new_path = _normalize_repo_path(mf.new_path) if mf.new_path else None

            if mf.change_type == ModificationType.RENAME:
                for candidate in (old_path, new_path):
                    if candidate and _is_included_source_file(candidate, extensions):
                        touched_paths.add(candidate)
            else:
                path = new_path or old_path
                if path and _is_included_source_file(path, extensions):
                    touched_paths.add(path)

        for path in touched_paths:
            bugfix_counts[path] += 1
            if strict_commit:
                strict_counts[path] += 1

    if skipped_mass_commits > 0:
        logger.info(
            "Skipped %d commits modifying more than %d files during labeling.",
            skipped_mass_commits,
            MAX_FILES_PER_COMMIT,
        )

    if not bugfix_counts:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    rows = [
        {
            "file_path": file_path,
            "label": 1 if count >= 1 else 0,
            "n_bugfix_commits": count,
            "label_strict": 1 if strict_counts[file_path] >= 1 else 0,
        }
        for file_path, count in sorted(bugfix_counts.items())
    ]
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def label_files_from_commits(
    commits_df: pd.DataFrame,
    window_start: datetime,
    window_end: datetime,
    extensions: tuple[str, ...] = (".py",),
) -> pd.DataFrame:
    """Count bug-fix commits per touched source file in [window_start, window_end) from commits_df."""
    start_utc = _ensure_utc(window_start)
    end_utc = _ensure_utc(window_end)
    if end_utc <= start_utc or commits_df.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    window_df = commits_df[
        (commits_df["commit_date"] >= pd.Timestamp(start_utc))
        & (commits_df["commit_date"] < pd.Timestamp(end_utc))
        & (~commits_df["is_mass_commit"].astype(bool))
        & (commits_df["is_bug_fix"].astype(bool))
    ]
    if window_df.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    has_strict_col = "is_issue_linked" in window_df.columns
    touched_by_commit: dict[str, set[str]] = defaultdict(set)
    strict_commits: set[str] = set()
    for row in window_df.itertuples(index=False):
        if has_strict_col and bool(row.is_issue_linked):
            strict_commits.add(row.commit_hash)
        old_path = row.old_path if isinstance(row.old_path, str) and row.old_path else None
        new_path = row.file_path if isinstance(row.file_path, str) and row.file_path else None
        if old_path:
            for candidate in (old_path, new_path):
                if candidate and _is_included_source_file(candidate, extensions):
                    touched_by_commit[row.commit_hash].add(candidate)
        else:
            path = new_path or old_path
            if path and _is_included_source_file(path, extensions):
                touched_by_commit[row.commit_hash].add(path)

    bugfix_counts: dict[str, int] = defaultdict(int)
    strict_counts: dict[str, int] = defaultdict(int)
    for commit_hash, paths in touched_by_commit.items():
        is_strict = commit_hash in strict_commits
        for path in paths:
            bugfix_counts[path] += 1
            if is_strict:
                strict_counts[path] += 1

    if not bugfix_counts:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    rows = [
        {
            "file_path": file_path,
            "label": 1 if count >= 1 else 0,
            "n_bugfix_commits": count,
            "label_strict": 1 if strict_counts[file_path] >= 1 else 0,
        }
        for file_path, count in sorted(bugfix_counts.items())
    ]
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def _sample_commit_messages(
    repo_path: Path,
    sample_size: int,
    seed: int = 42,
) -> tuple[list[tuple[str, str, bool]], list[tuple[str, str, bool]]]:
    """Classify non-merge commits and return random (subject, reason, from_body) samples."""
    # Read commit bodies with git log instead of PyDriller so auditing thousands of
    # commits completes in well under a second without computing file diffs.
    raw = run_git(["log", "--no-merges", "--format=%B%x1e", "HEAD"], cwd=repo_path)
    messages = [msg.strip() for msg in raw.split("\x1e") if msg.strip()]

    bug_fixes: list[tuple[str, str, bool]] = []
    non_bug_fixes: list[tuple[str, str, bool]] = []
    for msg in messages:
        subject = msg.splitlines()[0].strip()
        is_fix, reason = classify_message(msg)
        # A bug match is body-only when classify_message matched the 3-line head
        # but BUG_PATTERN does not match the subject line alone.
        from_body = is_fix and not bool(BUG_PATTERN.search(subject))
        entry = (subject, reason, from_body)
        if is_fix:
            bug_fixes.append(entry)
        else:
            non_bug_fixes.append(entry)

    rng = random.Random(seed)
    sampled_fixes = rng.sample(bug_fixes, min(sample_size, len(bug_fixes)))
    sampled_non_fixes = rng.sample(non_bug_fixes, min(sample_size, len(non_bug_fixes)))
    return sampled_fixes, sampled_non_fixes


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for commit bug-fix labeling and auditing."""
    parser = argparse.ArgumentParser(
        description="Classify and audit commit messages for bug-fix labeling."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser(
        "audit",
        help="Sample bug-fix and non-bug-fix commit messages for manual inspection.",
    )
    audit_parser.add_argument(
        "repo_path",
        type=Path,
        help="Path to the local git repository.",
    )
    audit_parser.add_argument(
        "--n",
        type=int,
        default=30,
        help="Number of commits to sample per class (default: 30).",
    )
    audit_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling commits (default: 42).",
    )
    audit_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional file path to write the UTF-8 audit report.",
    )

    strict_parser = subparsers.add_parser(
        "audit-strict",
        help="Sample strict issue-linked commits and report broad vs strict counts.",
    )
    strict_parser.add_argument(
        "repo",
        help="Repository path or short name (e.g. requests, flask).",
    )
    strict_parser.add_argument(
        "--repos-dir",
        type=Path,
        default=Path("data/repos"),
        help="Base directory for short repo names (default: data/repos).",
    )
    strict_parser.add_argument("--n", type=int, default=30, help="Sample size (default: 30).")
    strict_parser.add_argument("--seed", type=int, default=7, help="Random seed (default: 7).")
    strict_parser.add_argument("--out", type=Path, default=None, help="Optional output file.")
    return parser


def _resolve_repo_path(repo_arg: str, repos_dir: Path = Path("data/repos")) -> Path:
    """Resolve either an explicit directory path or a short repo alias under repos_dir."""
    direct = Path(repo_arg)
    if direct.is_dir():
        return direct
    alias = REPO_FOLDER_ALIASES.get(repo_arg.lower(), repo_arg)
    candidate = repos_dir / alias
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(f"Repository directory does not exist: {repo_arg}")


def _extract_numstat_files(numstat_blob: str) -> list[str]:
    """Parse changed file paths from a `git log --numstat -M -z` record tail."""
    tokens = numstat_blob.lstrip("\x00\r\n").split("\x00")
    files: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx].lstrip("\r\n")
        if not tok:
            idx += 1
            continue
        parts = tok.split("\t", 2)
        if len(parts) < 3:
            idx += 1
            continue
        path_part = parts[2]
        if path_part == "" and idx + 2 < len(tokens):
            old_p = _normalize_repo_path(tokens[idx + 1])
            new_p = _normalize_repo_path(tokens[idx + 2])
            files.append(f"{old_p} -> {new_p}")
            idx += 3
        else:
            files.append(_normalize_repo_path(path_part))
            idx += 1
    return files


def audit_strict_commits(
    repo_path: Path,
    sample_size: int = 30,
    seed: int = 7,
) -> dict[str, object]:
    """Audit broad vs strict issue-linked commits and sample strict positives at random."""
    result = subprocess.run(
        [
            "git",
            "-c",
            "core.quotepath=false",
            "log",
            "--no-merges",
            "--numstat",
            "-M",
            "-z",
            "--format=%x1e%H%x1f%s%x1f%B%x1f",
            "HEAD",
        ],
        cwd=repo_path,
        capture_output=True,
        shell=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git log failed in {repo_path}: {stderr}")

    raw_text = result.stdout.decode("utf-8", errors="replace")
    total_commits = 0
    broad_positives = 0
    strict_entries: list[dict[str, object]] = []

    for record in raw_text.split("\x1e"):
        record = record.lstrip("\x00\r\n")
        if not record:
            continue
        parts = record.split("\x1f", 3)
        if len(parts) < 4:
            continue
        commit_hash, subject, full_message, numstat_blob = parts
        total_commits += 1
        if is_bug_fix(full_message):
            broad_positives += 1
        matched_ref = match_issue_link(full_message)
        if matched_ref is not None:
            strict_entries.append(
                {
                    "commit_hash": commit_hash,
                    "subject": subject.strip(),
                    "matched_ref": matched_ref,
                    "files": _extract_numstat_files(numstat_blob),
                }
            )

    strict_positives = len(strict_entries)
    share = (strict_positives / broad_positives) if broad_positives > 0 else 0.0
    rng = random.Random(seed)
    sampled = rng.sample(strict_entries, min(sample_size, strict_positives))
    return {
        "repo_path": str(repo_path),
        "total_commits": total_commits,
        "broad_positives": broad_positives,
        "strict_positives": strict_positives,
        "strict_over_broad": share,
        "sampled": sampled,
    }


def _format_audit_strict_report(audit_data: dict[str, object]) -> str:
    """Format strict issue-linked commit sample without any synthetic labels."""
    broad = int(audit_data["broad_positives"])  # type: ignore[arg-type]
    strict = int(audit_data["strict_positives"])  # type: ignore[arg-type]
    share = float(audit_data["strict_over_broad"])  # type: ignore[arg-type]
    sampled: list[dict[str, object]] = audit_data["sampled"]  # type: ignore[assignment]

    lines = [
        f"Repository: {audit_data['repo_path']}",
        f"Broad positives: {broad} | Strict positives: {strict} | strict/broad: {share:.2%}",
        f"Sampled strict commits ({len(sampled)}):",
        "",
    ]
    for idx, entry in enumerate(sampled, start=1):
        files_list: list[str] = entry["files"]  # type: ignore[assignment]
        files_str = ", ".join(files_list) if files_list else "(no files)"
        lines.append(
            f"{idx:2d}. {str(entry['commit_hash'])[:12]} | ref: {entry['matched_ref']} | {entry['subject']}"
        )
        lines.append(f"    files: {files_str}")
    return "\n".join(lines)


def _format_audit_report(
    fixes: list[tuple[str, str, bool]],
    non_fixes: list[tuple[str, str, bool]],
) -> str:
    """Format sampled bug-fix and non-bug-fix commits with reasons and body counts."""
    lines: list[str] = []
    body_fixes = sum(1 for _, _, from_body in fixes if from_body)
    lines.append(f"=== BUG FIX ({len(fixes)} sampled) ===")
    lines.append(f"Flagged due to body match: {body_fixes} of {len(fixes)}")
    for idx, (subject, reason, from_body) in enumerate(fixes, start=1):
        tag = f"{reason} (body)" if from_body else reason
        lines.append(f"{idx:2d}. [{tag}] {subject}")

    body_non_fixes = sum(1 for _, _, from_body in non_fixes if from_body)
    lines.append(f"\n=== NOT BUG FIX ({len(non_fixes)} sampled) ===")
    lines.append(f"Flagged due to body match: {body_non_fixes} of {len(non_fixes)}")
    for idx, (subject, reason, from_body) in enumerate(non_fixes, start=1):
        tag = f"{reason} (body)" if from_body else reason
        lines.append(f"{idx:2d}. [{tag}] {subject}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the labeling CLI command."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    if args.command == "audit":
        if not args.repo_path.is_dir():
            raise FileNotFoundError(
                f"Repository directory does not exist: {args.repo_path}"
            )
        fixes, non_fixes = _sample_commit_messages(
            args.repo_path,
            sample_size=args.n,
            seed=args.seed,
        )
        report = _format_audit_report(fixes, non_fixes)
        print(report)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report + "\n", encoding="utf-8")
    elif args.command == "audit-strict":
        repo_path = _resolve_repo_path(args.repo, repos_dir=args.repos_dir)
        audit_data = audit_strict_commits(repo_path, sample_size=args.n, seed=args.seed)
        report = _format_audit_strict_report(audit_data)
        print(report)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
