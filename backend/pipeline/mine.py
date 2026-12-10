from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import threading
import time
from typing import Any, Callable

from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from backend.pipeline.features import (
    COMPLEXITY_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    MAX_FILE_BYTES,
    MAX_FILES_PER_COMMIT,
    _is_included_source_file,
    _normalize_repo_path,
    compute_complexity_metrics,
    normalize_complexity_df,
)
from backend.pipeline.ingest import run_git
from backend.pipeline.labeling import BUG_PATTERN, EXCLUDE_PATTERN, ISSUE_LINK, is_bug_fix, is_issue_linked

logger = logging.getLogger(__name__)

COMMIT_TABLE_COLUMNS: list[str] = [
    "commit_hash",
    "author",
    "author_email",
    "commit_date",
    "author_date",
    "message_subject",
    "message_body",
    "file_path",
    "old_path",
    "added",
    "deleted",
    "is_binary",
    "is_bug_fix",
    "is_issue_linked",
    "is_mass_commit",
]


def _mine_config_hash() -> str:
    """Compute the same 8-char config digest used by dataset.label_config_hash."""
    import hashlib
    from backend.pipeline.features import EXCLUDED_DIRS, EXCLUDED_NAMES, GENERATED_DATA_RULES

    parts = [
        BUG_PATTERN.pattern,
        ISSUE_LINK.pattern,
        EXCLUDE_PATTERN.pattern,
        str(MAX_FILES_PER_COMMIT),
        str(FEATURE_SCHEMA_VERSION),
        repr(sorted(EXCLUDED_DIRS)),
        repr(sorted(EXCLUDED_NAMES)),
        repr([name for name, _ in GENERATED_DATA_RULES]),
        repr((".py",)),
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:8]


def _commit_cache_path(cache_dir: Path, repo_name: str, head_sha: str) -> Path:
    """Return the commit-table cache path for repo_name at head_sha."""
    cfg_hash = _mine_config_hash()
    return cache_dir / f"{repo_name}_commits_{cfg_hash}_{head_sha}.csv"


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame to .tmp and atomically move into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _load_cached_commits(cache_path: Path) -> pd.DataFrame | None:
    """Load cached commit table if valid and all required columns exist."""
    try:
        df = pd.read_csv(
            cache_path,
            dtype={"commit_hash": str, "file_path": str},
            keep_default_na=True,
        )
    except Exception as exc:
        logger.warning("Failed to read commit cache %s (%s); remine.", cache_path, exc)
        return None

    missing = set(COMMIT_TABLE_COLUMNS) - set(df.columns)
    if missing:
        logger.warning(
            "Commit cache %s missing columns %s; remine.",
            cache_path,
            sorted(missing),
        )
        return None

    df["commit_date"] = pd.to_datetime(df["commit_date"], utc=True)
    df["author_date"] = pd.to_datetime(df["author_date"], utc=True)
    df["old_path"] = df["old_path"].where(df["old_path"].notna(), None)
    df["author"] = df["author"].fillna("")
    df["author_email"] = df["author_email"].fillna("")
    df["message_subject"] = df["message_subject"].fillna("")
    df["message_body"] = df["message_body"].fillna("")
    return df


def _parse_numstat_z_tokens(numstat_blob: str) -> list[tuple[int, int, bool, str, str | None]]:
    """Parse NUL-delimited `git log --numstat -M -z` entries into (added, deleted, is_binary, new_path, old_path)."""
    tokens = numstat_blob.lstrip("\x00\r\n").split("\x00")
    entries: list[tuple[int, int, bool, str, str | None]] = []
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

        added_s, deleted_s, path_part = parts
        is_binary = added_s == "-" or deleted_s == "-"
        added = 0 if is_binary else int(added_s)
        deleted = 0 if is_binary else int(deleted_s)

        # With -z, renames emit: `<added>\t<deleted>\t\x00<old_path>\x00<new_path>\x00`.
        if path_part == "" and idx + 2 < len(tokens):
            old_path = _normalize_repo_path(tokens[idx + 1])
            new_path = _normalize_repo_path(tokens[idx + 2])
            entries.append((added, deleted, is_binary, new_path, old_path))
            idx += 3
        else:
            new_path = _normalize_repo_path(path_part)
            entries.append((added, deleted, is_binary, new_path, None))
            idx += 1
    return entries


def _run_cancellable_subprocess(
    cmd: list[str],
    cwd: Path,
    cancel_check: Callable[[], bool] | None,
    on_process: Callable[[subprocess.Popen[bytes] | None], None] | None,
) -> tuple[int, bytes, bytes]:
    """Run cmd via Popen and poll stdout/stderr cleanly while supporting cancellation."""
    if cancel_check is None and on_process is None:
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, shell=False)
        return res.returncode, res.stdout, res.stderr

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
    )
    if on_process is not None:
        on_process(proc)

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain(stream: Any, target: list[bytes]) -> None:
        if stream is not None:
            target.append(stream.read())

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()
    try:
        while proc.poll() is None:
            if cancel_check is not None and cancel_check():
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
                raise InterruptedError("Operation cancelled.")
            time.sleep(0.05)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Operation cancelled.")
        return int(proc.returncode or 0), b"".join(stdout_chunks), b"".join(stderr_chunks)
    finally:
        if on_process is not None:
            on_process(None)


def build_commit_table(
    repo_path: Path,
    cache_dir: Path | None = None,
    ref: str = "HEAD",
    cancel_check: Callable[[], bool] | None = None,
    on_process: Callable[[subprocess.Popen[bytes] | None], None] | None = None,
) -> pd.DataFrame:
    """Mine all non-merge commits reachable from ref in one `git log` pass and optionally cache as CSV."""
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {repo_path}")

    ref_sha = run_git(["rev-parse", ref], cwd=repo_path)
    cache_path = (
        _commit_cache_path(cache_dir, repo_path.name, ref_sha)
        if cache_dir is not None
        else None
    )
    if cache_path is not None and cache_path.is_file():
        cached = _load_cached_commits(cache_path)
        if cached is not None:
            logger.info("Loaded commit table from cache %s (%d rows).", cache_path, len(cached))
            return cached

    # Use %ct (committer UTC epoch), %at (author UTC epoch), and %B (full raw message
    # preserving blank separator lines so 3-line head slicing matches PyDriller's commit.msg).
    cmd = [
        "git",
        "log",
        "--no-merges",
        "--reverse",
        "--date=iso-strict",
        "--numstat",
        "-M",
        "-z",
        "--format=%x1e%H%x1f%an%x1f%ae%x1f%ct%x1f%at%x1f%s%x1f%B%x1f",
        ref,
    ]
    try:
        returncode, stdout_bytes, stderr_bytes = _run_cancellable_subprocess(
            cmd=cmd,
            cwd=repo_path,
            cancel_check=cancel_check,
            on_process=on_process,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to execute git log in {repo_path}: {exc}") from exc

    if returncode != 0:
        stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git log failed (exit {returncode}): {stderr}")

    raw_text = stdout_bytes.decode("utf-8", errors="replace")
    rows: list[dict[str, Any]] = []
    skipped_mass_commits = 0

    for record in raw_text.split("\x1e"):
        record = record.lstrip("\x00\r\n")
        if not record:
            continue
        parts = record.split("\x1f", 7)
        if len(parts) < 8:
            continue

        commit_hash, author, email, ct_raw, at_raw, subject, full_message, numstat_blob = parts
        commit_dt = datetime.fromtimestamp(int(ct_raw), tz=timezone.utc)
        author_dt = datetime.fromtimestamp(int(at_raw), tz=timezone.utc)

        bugfix = is_bug_fix(full_message)
        linked = is_issue_linked(full_message)
        body_clean = (
            full_message.split("\n", 1)[1].strip()
            if "\n" in full_message
            else ""
        )

        file_entries = _parse_numstat_z_tokens(numstat_blob)
        is_mass = len(file_entries) > MAX_FILES_PER_COMMIT
        if is_mass:
            skipped_mass_commits += 1

        for added, deleted, is_binary, file_path, old_path in file_entries:
            rows.append(
                {
                    "commit_hash": commit_hash,
                    "author": author,
                    "author_email": email,
                    "commit_date": commit_dt,
                    "author_date": author_dt,
                    "message_subject": subject,
                    "message_body": body_clean,
                    "file_path": file_path,
                    "old_path": old_path,
                    "added": added,
                    "deleted": deleted,
                    "is_binary": is_binary,
                    "is_bug_fix": bugfix,
                    "is_issue_linked": linked,
                    "is_mass_commit": is_mass,
                }
            )

    logger.info(
        "Mined %d (commit, file) rows; %d commits exceeded MAX_FILES_PER_COMMIT=%d.",
        len(rows),
        skipped_mass_commits,
        MAX_FILES_PER_COMMIT,
    )

    if not rows:
        df = pd.DataFrame(columns=COMMIT_TABLE_COLUMNS)
        df["commit_date"] = pd.to_datetime(df["commit_date"], utc=True)
        df["author_date"] = pd.to_datetime(df["author_date"], utc=True)
    else:
        df = pd.DataFrame(rows, columns=COMMIT_TABLE_COLUMNS)
        df["commit_date"] = pd.to_datetime(df["commit_date"], utc=True)
        df["author_date"] = pd.to_datetime(df["author_date"], utc=True)

    if cache_path is not None:
        _write_csv_atomic(df, cache_path)
    return df


def list_snapshot_blobs(
    repo_path: Path,
    commit_hash: str,
    extensions: tuple[str, ...] = (".py",),
) -> list[tuple[str, str]]:
    """Return sorted (file_path, blob_sha) pairs for included source files at commit_hash."""
    result = subprocess.run(
        ["git", "ls-tree", "-r", "-z", commit_hash],
        cwd=repo_path,
        capture_output=True,
        shell=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git ls-tree failed (exit {result.returncode}): {stderr}")

    raw = result.stdout.decode("utf-8", errors="replace")
    blobs: list[tuple[str, str]] = []
    for entry in raw.split("\x00"):
        if not entry:
            continue
        meta_part, _, path_part = entry.partition("\t")
        if not path_part:
            continue
        meta_fields = meta_part.split()
        if len(meta_fields) < 3 or meta_fields[1] != "blob":
            continue
        norm_path = _normalize_repo_path(path_part)
        if _is_included_source_file(norm_path, extensions):
            blobs.append((norm_path, meta_fields[2]))

    blobs.sort(key=lambda item: item[0])
    return blobs


def _analyze_blob_worker(args: tuple[str, str, str]) -> tuple[str, str]:
    """Top-level worker function for Windows ProcessPoolExecutor Lizard analysis."""
    blob_sha, file_path, source_code = args
    # Legacy run_git(['show', ...]) stripped leading/trailing whitespace; match that input.
    metrics = compute_complexity_metrics(file_path, source_code.strip())
    return blob_sha, json.dumps(metrics, allow_nan=False)


def _read_blobs_batch(
    repo_path: Path,
    missing_blobs: list[tuple[str, str]],
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Read missing git blobs via a single persistent `git cat-file --batch` process."""
    proc = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=repo_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    to_analyze: list[tuple[str, str, str]] = []
    skipped_shas: list[str] = []
    try:
        for sha, file_path in missing_blobs:
            proc.stdin.write(f"{sha}\n".encode("ascii"))
            proc.stdin.flush()

            header = proc.stdout.readline().decode("utf-8", errors="replace").strip()
            parts = header.split()
            if len(parts) < 3 or parts[1] == "missing":
                raise RuntimeError(f"git cat-file --batch could not read blob {sha}: {header}")

            size = int(parts[2])
            content_bytes = proc.stdout.read(size)
            # Consume trailing LF separator after blob payload.
            proc.stdout.read(1)

            if size > MAX_FILE_BYTES:
                skipped_shas.append(sha)
                continue

            source_code = content_bytes.decode("utf-8", errors="replace")
            to_analyze.append((sha, file_path, source_code))
    finally:
        proc.stdin.close()
        proc.wait()
        if proc.returncode != 0:
            stderr = proc.stderr.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git cat-file --batch failed: {stderr}")

    if skipped_shas:
        logger.info(
            "Skipped %d blob(s) exceeding %d bytes during Lizard analysis.",
            len(skipped_shas),
            MAX_FILE_BYTES,
        )
    return to_analyze, skipped_shas


def _init_lizard_db(conn: sqlite3.Connection) -> None:
    """Ensure the SQLite lizard cache table exists."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS lizard (blob_sha TEXT PRIMARY KEY, metrics_json TEXT NOT NULL)"
    )


def _query_lizard_cache(
    conn: sqlite3.Connection,
    shas: list[str],
) -> dict[str, str]:
    """Fetch cached metrics_json rows for shas in chunked IN queries."""
    cached: dict[str, str] = {}
    chunk_size = 900
    for start in range(0, len(shas), chunk_size):
        chunk = shas[start : start + chunk_size]
        placeholders = ",".join("?" for _ in chunk)
        cur = conn.execute(
            f"SELECT blob_sha, metrics_json FROM lizard WHERE blob_sha IN ({placeholders})",
            chunk,
        )
        for sha, payload in cur.fetchall():
            cached[sha] = payload
    return cached


def extract_complexity_cached(
    repo_path: Path,
    file_blobs: list[tuple[str, str]],
    db_path: Path | None = None,
    max_workers: int | None = None,
) -> tuple[pd.DataFrame, int, int]:
    """Compute or load Lizard complexity metrics keyed by git blob SHA."""
    if not file_blobs:
        return pd.DataFrame(columns=COMPLEXITY_COLUMNS), 0, 0

    unique_sha_paths: dict[str, str] = {}
    for file_path, sha in file_blobs:
        unique_sha_paths.setdefault(sha, file_path)

    cached_map: dict[str, str] = {}
    conn: sqlite3.Connection | None = None
    if db_path is not None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        _init_lizard_db(conn)
        cached_map = _query_lizard_cache(conn, list(unique_sha_paths.keys()))

    try:
        missing_pairs = [
            (sha, path)
            for sha, path in unique_sha_paths.items()
            if sha not in cached_map
        ]

        hits = sum(1 for _, sha in file_blobs if sha in cached_map)
        misses = len(missing_pairs)

        if missing_pairs:
            to_analyze, skipped_shas = _read_blobs_batch(repo_path, missing_pairs)
            new_entries: list[tuple[str, str]] = [(sha, "null") for sha in skipped_shas]

            workers = (
                min(8, os.cpu_count() or 1)
                if max_workers is None
                else max(1, max_workers)
            )
            if len(to_analyze) >= 16 and workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    new_entries.extend(pool.map(_analyze_blob_worker, to_analyze))
            else:
                new_entries.extend(_analyze_blob_worker(item) for item in to_analyze)

            for sha, payload in new_entries:
                cached_map[sha] = payload

            if conn is not None and new_entries:
                conn.executemany(
                    "INSERT INTO lizard (blob_sha, metrics_json) VALUES (?, ?) "
                    "ON CONFLICT(blob_sha) DO NOTHING",
                    new_entries,
                )
                conn.commit()
    finally:
        if conn is not None:
            conn.close()

    rows: list[dict[str, Any]] = []
    for file_path, sha in file_blobs:
        payload = cached_map.get(sha, "null")
        if payload == "null":
            continue
        metrics = json.loads(payload)
        rows.append({"file_path": file_path, **metrics})

    return normalize_complexity_df(rows), hits, misses


def fetch_file_add_history(
    repo_path: Path,
    file_snapshots: dict[str, str],
) -> dict[str, list[tuple[datetime, datetime]]]:
    """Query `git log --diff-filter=A --follow` once per distinct file for exact file_age_days parity."""
    history: dict[str, list[tuple[datetime, datetime]]] = {}
    for file_path, snapshot_hash in file_snapshots.items():
        # Querying against the latest snapshot where file_path existed preserves both
        # rename (-R) and copy (-C) ancestry that `git log --numstat -M` does not emit.
        raw = run_git(
            [
                "log",
                "--diff-filter=A",
                "--follow",
                "--format=%ct:%at",
                snapshot_hash,
                "--",
                file_path,
            ],
            cwd=repo_path,
        )
        pairs: list[tuple[datetime, datetime]] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue
            ct_s, at_s = line.split(":", 1)
            pairs.append(
                (
                    datetime.fromtimestamp(int(ct_s), tz=timezone.utc),
                    datetime.fromtimestamp(int(at_s), tz=timezone.utc),
                )
            )
        history[file_path] = pairs
    return history
