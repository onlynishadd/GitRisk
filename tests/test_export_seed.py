from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from backend.api.db import FileRisk, Job, Repo, configure_database, session_scope
from scripts.export_seed import export_seed_files, main


def test_export_seed_schema_and_index(tmp_path: Path) -> None:
    """export_seed_files writes expected schema fields, omits raw risk_score, and writes index.json."""
    db_path = tmp_path / "seed_test.db"
    db_url = f"sqlite:///{db_path}"
    configure_database(db_url)

    with session_scope() as db:
        repo = Repo(
            url="https://github.com/psf/requests",
            owner="psf",
            name="requests",
        )
        db.add(repo)
        db.commit()
        db.refresh(repo)

        job = Job(
            id="seed-job-1",
            repo_id=repo.id,
            status="done",
            stage="done",
            model_name="psf__requests",
            trained_at=datetime(2026, 12, 10, 9, 0, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 12, 10, 9, 5, 0, tzinfo=timezone.utc),
        )
        db.add(job)
        db.commit()

        db.add_all(
            [
                FileRisk(
                    job_id=job.id,
                    file_path="src/requests/models.py",
                    risk_score=0.95,
                    risk_percentile=100.0,
                    risk_level="high",
                    rank=1,
                    nloc=520,
                    reasons_json=json.dumps(
                        [
                            {
                                "feature": "churn",
                                "value": 120,
                                "shap_value": 0.4,
                                "direction": "increases",
                                "percentile": 92.0,
                                "text": "high churn",
                            }
                        ]
                    ),
                    functions_json=json.dumps(
                        [
                            {
                                "name": "prepare",
                                "start_line": 10,
                                "end_line": 60,
                                "ccn": 12,
                                "nloc": 50,
                                "parameter_count": 3,
                                "flags": [],
                            }
                        ]
                    ),
                ),
                FileRisk(
                    job_id=job.id,
                    file_path="src/requests/hooks.py",
                    risk_score=0.15,
                    risk_percentile=50.0,
                    risk_level="low",
                    rank=2,
                    nloc=None,
                    reasons_json="[]",
                    functions_json="[]",
                ),
            ]
        )
        db.commit()

    out_dir = tmp_path / "seed"
    written = export_seed_files(["psf/requests"], out_dir=out_dir, database_url=db_url)
    assert len(written) == 2

    repo_seed = json.loads((out_dir / "psf__requests.json").read_text(encoding="utf-8"))
    assert repo_seed["repo"] == "psf/requests"
    assert repo_seed["url"] == "https://github.com/psf/requests"
    assert repo_seed["analysis_date"] == "2026-12-10T09:05:00Z"
    assert repo_seed["model_name"] == "psf__requests"
    assert repo_seed["trained_at"] == "2026-12-10T09:00:00Z"
    assert "truncated" not in repo_seed
    assert len(repo_seed["files"]) == 2

    first_row = repo_seed["files"][0]
    assert set(first_row.keys()) == {"rank", "path", "percentile", "level", "nloc", "reasons", "functions"}
    assert "risk_score" not in first_row
    assert first_row["nloc"] == 520

    second_row = repo_seed["files"][1]
    assert set(second_row.keys()) == {"rank", "path", "percentile", "level", "reasons", "functions"}
    assert "nloc" not in second_row

    index_data = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    assert index_data == [
        {
            "repo": "psf/requests",
            "date": "2026-12-10T09:05:00Z",
            "file_count": 2,
        }
    ]


def test_export_seed_truncates_when_exceeding_size_limit(tmp_path: Path) -> None:
    """When serialized seed JSON exceeds max_bytes, keep top 500 rows with truncated=True and total_files."""
    db_path = tmp_path / "large_seed.db"
    db_url = f"sqlite:///{db_path}"
    configure_database(db_url)

    with session_scope() as db:
        repo = Repo(url="https://github.com/org/bigrepo", owner="org", name="bigrepo")
        db.add(repo)
        db.commit()
        db.refresh(repo)

        job = Job(
            id="big-job",
            repo_id=repo.id,
            status="done",
            stage="done",
            model_name="org__bigrepo",
            trained_at=datetime(2026, 12, 10, 8, 0, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 12, 10, 8, 10, 0, tzinfo=timezone.utc),
        )
        db.add(job)
        db.commit()

        long_reason = json.dumps(
            [
                {
                    "feature": "churn",
                    "value": 500,
                    "shap_value": 0.9,
                    "direction": "increases",
                    "percentile": 99.0,
                    "text": "x" * 700,
                }
            ]
        )
        db.add_all(
            [
                FileRisk(
                    job_id=job.id,
                    file_path=f"pkg/mod_{i:04d}.py",
                    risk_score=0.5,
                    risk_percentile=round(100.0 * (600 - i) / 600, 2),
                    risk_level="high" if i < 60 else "low",
                    rank=i + 1,
                    nloc=100 + i,
                    reasons_json=long_reason,
                    functions_json="[]",
                )
                for i in range(600)
            ]
        )
        db.commit()

    out_dir = tmp_path / "seed_large"
    export_seed_files(
        ["org/bigrepo"],
        out_dir=out_dir,
        database_url=db_url,
        max_bytes=400 * 1024,
        truncated_limit=500,
    )

    data = json.loads((out_dir / "org__bigrepo.json").read_text(encoding="utf-8"))
    assert data["truncated"] is True
    assert data["total_files"] == 600
    assert len(data["files"]) == 500
    assert data["files"][0]["rank"] == 1
    assert data["files"][-1]["rank"] == 500

    idx = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    assert idx[0]["file_count"] == 500


def test_export_seed_cli_missing_repo_returns_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI exits with code 1 and informative error when repository does not exist."""
    db_path = tmp_path / "empty.db"
    db_url = f"sqlite:///{db_path}"
    configure_database(db_url)

    rc = main(["missing/repo", "--out-dir", str(tmp_path / "out"), "--db-url", db_url])
    assert rc == 1
    captured = capsys.readouterr()
    assert "missing/repo" in captured.err
