from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from sqlalchemy import desc, func, select

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api.db import FileRisk, Job, Repo, configure_database, get_database_url, session_scope

DEFAULT_SEED_DIR = ROOT / "frontend" / "public" / "seed"
MAX_SEED_BYTES = 400 * 1024
TRUNCATED_ROW_LIMIT = 500


def _iso_utc(dt: datetime | None) -> str | None:
    """Serialize naive or aware datetime as UTC ISO-8601 with trailing Z."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_repo_slug(slug: str) -> tuple[str, str]:
    """Parse an owner/name CLI argument cleanly."""
    cleaned = slug.strip().strip("/")
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Expected 'owner/name', got: {slug!r}")
    return parts[0], parts[1]


def _serialize_json_bytes(payload: Any) -> bytes:
    """Serialize JSON compactly so seed payloads stay small on static hosts."""
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _build_seed_row(risk: FileRisk) -> dict[str, Any]:
    """Extract only the fields rendered by the dashboard for a single file row."""
    row: dict[str, Any] = {
        "rank": int(risk.rank),
        "path": risk.file_path,
        "percentile": float(risk.risk_percentile),
        "level": risk.risk_level,
    }
    if risk.nloc is not None:
        row["nloc"] = int(risk.nloc)
    row["reasons"] = json.loads(risk.reasons_json)
    row["functions"] = json.loads(risk.functions_json)
    return row


def export_seed_files(
    repo_slugs: list[str],
    out_dir: Path = DEFAULT_SEED_DIR,
    database_url: str | None = None,
    max_bytes: int = MAX_SEED_BYTES,
    truncated_limit: int = TRUNCATED_ROW_LIMIT,
) -> list[tuple[Path, int]]:
    """Export static seed JSON payloads and index.json for analyzed repositories."""
    if not repo_slugs:
        raise ValueError("Provide at least one owner/name repository to export.")

    resolved_db_url = database_url or get_database_url()
    configure_database(resolved_db_url)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[tuple[Path, int]] = []
    index_entries: list[dict[str, Any]] = []

    with session_scope() as db:
        for slug in repo_slugs:
            owner, name = _parse_repo_slug(slug)
            repo = db.scalar(
                select(Repo).where(
                    func.lower(Repo.owner) == owner.lower(),
                    func.lower(Repo.name) == name.lower(),
                )
            )
            if repo is None:
                raise LookupError(f"Repository '{owner}/{name}' was not found in the database.")

            latest_done = db.scalar(
                select(Job)
                .where(Job.repo_id == repo.id, Job.status == "done")
                .order_by(desc(Job.finished_at), desc(Job.created_at))
                .limit(1)
            )
            if latest_done is None:
                raise LookupError(
                    f"Repository '{repo.owner}/{repo.name}' has no finished analysis job."
                )

            risks = db.scalars(
                select(FileRisk)
                .where(FileRisk.job_id == latest_done.id)
                .order_by(FileRisk.rank.asc())
            ).all()

            all_rows = [_build_seed_row(r) for r in risks]
            total_files = len(all_rows)
            analysis_date = _iso_utc(
                latest_done.finished_at or latest_done.trained_at or latest_done.created_at
            )
            trained_date = _iso_utc(latest_done.trained_at)
            canonical_slug = f"{repo.owner}/{repo.name}"
            canonical_url = f"https://github.com/{canonical_slug}"

            payload: dict[str, Any] = {
                "repo": canonical_slug,
                "url": canonical_url,
                "analysis_date": analysis_date,
                "model_name": latest_done.model_name,
                "trained_at": trained_date,
                "files": all_rows,
            }
            payload_bytes = _serialize_json_bytes(payload)

            if len(payload_bytes) > max_bytes:
                payload = {
                    "repo": canonical_slug,
                    "url": canonical_url,
                    "analysis_date": analysis_date,
                    "model_name": latest_done.model_name,
                    "trained_at": trained_date,
                    "truncated": True,
                    "total_files": total_files,
                    "files": all_rows[:truncated_limit],
                }
                payload_bytes = _serialize_json_bytes(payload)

            seed_path = out_dir / f"{repo.owner}__{repo.name}.json"
            seed_path.write_bytes(payload_bytes)
            written.append((seed_path, len(payload_bytes)))

            index_entries.append(
                {
                    "repo": canonical_slug,
                    "date": analysis_date,
                    "file_count": len(payload["files"]),
                }
            )

    index_path = out_dir / "index.json"
    index_bytes = _serialize_json_bytes(index_entries)
    index_path.write_bytes(index_bytes)
    written.append((index_path, len(index_bytes)))
    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export analyzed repositories from SQLite into frontend/public/seed JSON files.",
    )
    parser.add_argument(
        "repos",
        nargs="+",
        help="One or more repositories formatted as owner/name.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_SEED_DIR,
        help="Destination directory for seed JSON files (default: frontend/public/seed).",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="Optional SQLAlchemy database URL (defaults to DATABASE_URL / local SQLite).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        written = export_seed_files(
            repo_slugs=args.repos,
            out_dir=args.out_dir,
            database_url=args.db_url,
        )
    except (ValueError, LookupError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for path, size_bytes in written:
        print(f"{path.as_posix()}: {size_bytes} bytes ({size_bytes / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
