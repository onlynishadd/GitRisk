from __future__ import annotations

import argparse
from datetime import datetime
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Sequence

from backend.api.config import get_allowed_hosts

logger = logging.getLogger(__name__)

# Enforce ASCII-only exact host + owner/repo segments (no credentials, queries, or fragments).
GITHUB_URL_PATTERN = re.compile(
    r"^https://([A-Za-z0-9.-]+)/([A-Za-z0-9_.-]{1,100})/([A-Za-z0-9_.-]{1,100}?)(?:\.git)?/?\Z",
    re.ASCII,
)


def parse_repo_url(
    url: str,
    allowed_hosts: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Validate an HTTPS repository URL against strict owner/repo and exact host rules."""
    if not isinstance(url, str):
        raise ValueError(f"Repository URL must be a string, got {type(url).__name__}")

    if not url or not url.isascii():
        raise ValueError("Repository URL must use plain ASCII characters.")

    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in url):
        raise ValueError("Repository URL must not contain whitespace or control characters.")

    match = GITHUB_URL_PATTERN.match(url)
    if not match:
        raise ValueError(
            "Repository URL must match https://github.com/<owner>/<repo>."
        )

    host, owner, repo = match.group(1), match.group(2), match.group(3)
    valid_hosts = {
        h.strip().lower()
        for h in (allowed_hosts if allowed_hosts is not None else get_allowed_hosts())
        if h.strip()
    }
    if host.lower() not in valid_hosts:
        raise ValueError(f"Repository host {host!r} is not allowed.")

    if owner.startswith("-") or repo.startswith("-"):
        raise ValueError("Owner and repository names must not start with '-'.")

    if owner in {".", ".."} or repo in {".", "..", ".git"} or repo.lower().endswith(".git"):
        raise ValueError("Not a valid repository owner or name.")

    return owner, repo


def run_git(args: list[str], cwd: Path | None = None) -> str:
    """Run git with an explicit argument list and return stripped stdout."""
    cmd = ["git", *args]
    logger.debug("Running git command: %s (cwd=%s)", cmd, cwd)
    try:
        # Force UTF-8 decoding with replacement because Windows defaults to cp1252,
        # which raises UnicodeDecodeError on commit metadata containing non-ASCII bytes.
        git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        result = subprocess.run(
            cmd,
            cwd=cwd,
            env=git_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to execute git command {cmd}: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.strip() or "(no stderr)"
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {result.returncode}): {stderr}"
        )

    return result.stdout.strip()


def clone_repo(url: str, dest_dir: Path) -> Path:
    """Clone a GitHub repository into dest_dir/<owner>__<repo> or fast-forward pull."""
    owner, name = parse_repo_url(url)
    target = dest_dir / f"{owner}__{name}"
    # Reconstruct the URL from validated components rather than forwarding raw input.
    canonical_url = f"https://github.com/{owner}/{name}.git"

    if (target / ".git").is_dir():
        logger.info("Existing clone found at %s; running git pull --ff-only.", target)
        run_git(["pull", "--ff-only"], cwd=target)
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Cloning %s into %s.", canonical_url, target)
        run_git(["-c", "credential.helper=", "clone", "--", canonical_url, str(target)])

    return target


def count_commits(repo_path: Path) -> int:
    """Return the total number of commits reachable from HEAD."""
    output = run_git(["rev-list", "--count", "HEAD"], cwd=repo_path)
    try:
        return int(output)
    except ValueError as exc:
        raise RuntimeError(
            f"Unexpected output from git rev-list --count HEAD: {output!r}"
        ) from exc


def _parse_iso_datetime(value: str) -> datetime:
    """Parse an ISO-8601 timestamp and ensure it is timezone-aware."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise RuntimeError(f"Expected timezone-aware commit timestamp, got {value!r}")
    return dt


def get_commit_date_range(repo_path: Path, ref: str = "HEAD") -> tuple[datetime, datetime]:
    """Return timezone-aware author dates of the first and last commits on ref."""
    last_raw = run_git(["log", "-1", "--format=%aI", ref], cwd=repo_path)
    if not last_raw:
        raise RuntimeError(f"No commits found on {ref} in {repo_path}")

    # Use --max-parents=0 instead of `git log -1 --reverse`, because Git applies `-1`
    # before `--reverse` and would otherwise return the newest commit again.
    roots_raw = run_git(
        ["log", "--max-parents=0", "--format=%aI", ref],
        cwd=repo_path,
    )
    root_lines = [line.strip() for line in roots_raw.splitlines() if line.strip()]
    if not root_lines:
        raise RuntimeError(f"Could not determine root commit date on {ref} in {repo_path}")

    first_date = min(_parse_iso_datetime(line) for line in root_lines)
    last_date = _parse_iso_datetime(last_raw)
    return first_date, last_date


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the repository ingestion CLI."""
    parser = argparse.ArgumentParser(
        description="Clone or update a GitHub repository and inspect its commit history."
    )
    parser.add_argument(
        "url",
        help="GitHub repository URL (https://github.com/<owner>/<repo>).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/repos"),
        help="Destination directory for cloned repositories (default: data/repos).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run repository ingestion from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    repo_path = clone_repo(args.url, args.dest)
    total_commits = count_commits(repo_path)
    first_date, last_date = get_commit_date_range(repo_path)

    print(f"Repository path: {repo_path}")
    print(f"Commit count: {total_commits}")
    print(f"Date range: {first_date.isoformat()} to {last_date.isoformat()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
