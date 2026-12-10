from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
from typing import Iterator

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from backend.api import db as api_db
from backend.api import services
from backend.api.db import FileRisk, Job, Repo, configure_database, session_scope
from backend.api.main import app
from backend.ml.train import FEATURES


@pytest.fixture()
def api_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Provide a TestClient backed by an isolated in-memory SQLite database."""
    configure_database("sqlite:///:memory:")
    with TestClient(app) as client:
        yield client


def test_health_endpoint(api_client: TestClient) -> None:
    """GET /health returns status ok."""
    resp = api_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "bad_url",
    [
        "not-a-url",
        "http://github.com/psf/requests",
        "https://gitlab.com/psf/requests",
        "https://github.com/a/b; whoami",
        "https://github.com/a/b`id`",
        " https://github.com/psf/requests",
        "https://github.com/psf/requests\n",
    ],
)
def test_analyze_rejects_invalid_and_injection_urls(
    api_client: TestClient,
    bad_url: str,
) -> None:
    """POST /analyze returns 422 on invalid URLs or shell injection attempts."""
    resp = api_client.post("/analyze", json={"repo_url": bad_url})
    assert resp.status_code == 422


def test_cors_allows_only_dev_origin(api_client: TestClient) -> None:
    """CORS allows http://localhost:5173 and does not allow arbitrary origins."""
    ok_resp = api_client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert ok_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked_resp = api_client.get("/health", headers={"Origin": "https://evil.example"})
    assert blocked_resp.headers.get("access-control-allow-origin") is None


def test_analyze_job_polling_and_risk_endpoints(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full happy path with stubbed run_analysis storing two fake file_risks rows."""

    def fake_run_analysis(job_id: str) -> None:
        with session_scope() as db:
            job = db.get(Job, job_id)
            assert job is not None
            job.status = "done"
            job.stage = "done"
            job.model_name = "psf__requests"
            job.model_features_json = json.dumps(["nloc", "churn"])
            job.trained_at = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
            job.finished_at = datetime(2026, 12, 8, 12, 1, tzinfo=timezone.utc)

            # Insert rank 2 before rank 1 to confirm GET /repos/{id}/risk sorts by rank.
            db.add(
                FileRisk(
                    job_id=job.id,
                    file_path="src/requests/utils.py",
                    risk_score=0.62,
                    risk_percentile=75.0,
                    risk_level="medium",
                    rank=2,
                    reasons_json=json.dumps(
                        [
                            {
                                "feature": "nloc",
                                "value": 400.0,
                                "shap_value": 0.4,
                                "direction": "increases",
                                "percentile": 80.0,
                                "text": "400 lines of code (higher than 80% of files)",
                            }
                        ]
                    ),
                    functions_json=json.dumps(
                        [
                            {
                                "name": "super_len",
                                "start_line": 10,
                                "end_line": 45,
                                "ccn": 12,
                                "nloc": 35,
                                "parameter_count": 1,
                                "flags": ["high_ccn>10"],
                            }
                        ]
                    ),
                )
            )
            db.add(
                FileRisk(
                    job_id=job.id,
                    file_path="src/requests/models.py",
                    risk_score=0.81,
                    risk_percentile=100.0,
                    risk_level="high",
                    rank=1,
                    reasons_json=json.dumps(
                        [
                            {
                                "feature": "churn",
                                "value": 120.0,
                                "shap_value": 0.9,
                                "direction": "increases",
                                "percentile": 95.0,
                                "text": "120 lines changed recently (higher than 95% of files)",
                            }
                        ]
                    ),
                    functions_json=json.dumps([]),
                )
            )
            db.commit()

    monkeypatch.setattr(services, "run_analysis", fake_run_analysis)

    create_resp = api_client.post(
        "/analyze",
        json={"repo_url": "https://github.com/psf/requests"},
    )
    assert create_resp.status_code == 202
    job_id = create_resp.json()["job_id"]
    assert isinstance(job_id, str) and len(job_id) > 0

    poll_resp = api_client.get(f"/jobs/{job_id}")
    assert poll_resp.status_code == 200
    job_data = poll_resp.json()
    assert job_data["status"] == "done"
    assert job_data["stage"] == "done"
    assert job_data["model_name"] == "psf__requests"
    assert job_data["features"] == ["nloc", "churn"]

    repos_resp = api_client.get("/repos")
    assert repos_resp.status_code == 200
    repos = repos_resp.json()
    assert len(repos) == 1
    assert repos[0]["owner"] == "psf"
    assert repos[0]["name"] == "requests"
    assert repos[0]["latest_job_id"] == job_id

    repo_id = repos[0]["id"]
    risk_resp = api_client.get(f"/repos/{repo_id}/risk?top=50")
    assert risk_resp.status_code == 200
    risk_payload = risk_resp.json()
    assert [f["rank"] for f in risk_payload["files"]] == [1, 2]
    assert [f["file_path"] for f in risk_payload["files"]] == [
        "src/requests/models.py",
        "src/requests/utils.py",
    ]
    assert risk_payload["files"][0]["risk_level"] == "high"
    assert risk_payload["files"][1]["functions"][0]["name"] == "super_len"


def test_unknown_job_and_risk_before_completion(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown job returns 404; risk endpoint returns 409 before completion and 404 if unknown repo."""
    missing_job = api_client.get("/jobs/does-not-exist")
    assert missing_job.status_code == 404

    missing_repo = api_client.get("/repos/9999/risk")
    assert missing_repo.status_code == 404

    monkeypatch.setattr(services, "run_analysis", lambda _job_id: None)
    resp = api_client.post("/analyze", json={"repo_url": "https://github.com/psf/requests"})
    assert resp.status_code == 202

    repos_resp = api_client.get("/repos")
    repo_id = repos_resp.json()[0]["id"]
    assert repos_resp.json()[0]["latest_job_id"] is None

    pending_risk = api_client.get(f"/repos/{repo_id}/risk")
    assert pending_risk.status_code == 409


def test_run_analysis_rejections_and_safe_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_analysis opens its own session, handles small/huge repos safely, and trains without age."""
    configure_database("sqlite:///:memory:")
    with session_scope() as db:
        repo = Repo(url="https://github.com/org/sample", owner="org", name="sample")
        db.add(repo)
        db.commit()
        db.refresh(repo)

        tiny_job = Job(id="job-tiny", repo_id=repo.id, status="queued", stage="queued")
        crash_job = Job(id="job-crash", repo_id=repo.id, status="queued", stage="queued")
        ok_job = Job(id="job-ok", repo_id=repo.id, status="queued", stage="queued")
        db.add_all([tiny_job, crash_job, ok_job])
        db.commit()

    monkeypatch.setattr(services, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(services, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(services, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(services, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(services, "REPORTS_DIR", tmp_path / "reports")

    def fake_clone_or_fetch(_url: str, dest: Path) -> Path:
        p = dest / "org__sample"
        (p / ".git").mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr(services, "_clone_or_fetch_repo", fake_clone_or_fetch)

    # 1. Tiny repo (< 100 commits) -> user-facing "not enough history" failure.
    monkeypatch.setattr(services, "count_commits", lambda _p: 12)
    services.run_analysis("job-tiny")
    with session_scope() as db:
        res_tiny = db.get(Job, "job-tiny")
        assert res_tiny is not None
        assert res_tiny.status == "failed"
        assert res_tiny.stage == "checking_history"
        assert res_tiny.error is not None and "not enough history" in res_tiny.error.lower()

    # 2. Internal crash -> generic safe error, never exposes traceback text.
    monkeypatch.setattr(
        services,
        "count_commits",
        lambda _p: (_ for _ in ()).throw(RuntimeError("internal secret path /etc/shadow")),
    )
    services.run_analysis("job-crash")
    with session_scope() as db:
        res_crash = db.get(Job, "job-crash")
        assert res_crash is not None
        assert res_crash.status == "failed"
        assert res_crash.error == "Analysis failed. Check the server logs."
        assert "shadow" not in res_crash.error

    # 3. Full mocked pipeline path trains xgboost_small without file_age_days and stores top files.
    monkeypatch.setattr(services, "count_commits", lambda _p: 250)
    monkeypatch.setattr(
        services,
        "get_commit_date_range",
        lambda _p: (
            datetime(2020, 1, 1, tzinfo=timezone.utc),
            datetime(2023, 6, 1, tzinfo=timezone.utc),
        ),
    )

    rng = np.random.default_rng(9)
    start = datetime(2020, 7, 1, tzinfo=timezone.utc)
    rows = []
    for c_idx in range(12):
        cutoff = (start + timedelta(days=c_idx * 90)).date().isoformat()
        for f_idx in range(12):
            row = {feat: float(rng.uniform(0.0, 10.0)) for feat in FEATURES}
            row["has_functions"] = 1
            row["nloc"] = float(rng.integers(20, 300))
            row["file_path"] = f"pkg/f{f_idx}.py"
            row["cutoff"] = cutoff
            row["label"] = 1 if f_idx < 4 else 0
            row["n_bugfix_commits"] = row["label"]
            rows.append(row)
    synth_df = pd.DataFrame(rows)
    monkeypatch.setattr(services, "build_dataset", lambda **_kwargs: synth_df)

    def fake_rank_repo(**_kwargs):
        return [
            {
                "rank": idx,
                "file_path": f"pkg/f{idx - 1}.py",
                "risk_score": 1.0 - idx * 0.05,
                "reasons": [
                    {
                        "feature": "nloc",
                        "value": 200.0,
                        "shap_value": 0.4,
                        "direction": "increases",
                        "percentile": 90.0,
                        "text": "200 lines of code (higher than 90% of files)",
                    },
                    {
                        "feature": "n_functions",
                        "value": 5.0,
                        "shap_value": -0.02,
                        "direction": "decreases",
                        "percentile": 50.0,
                        "text": "5 functions in file",
                    },
                    {
                        "feature": "churn",
                        "value": 1.0,
                        "shap_value": -0.25,
                        "direction": "decreases",
                        "percentile": 10.0,
                        "text": "1 lines changed recently (lower than 80% of files)",
                    },
                ],
                "functions": [],
            }
            for idx in range(1, 13)
        ]

    monkeypatch.setattr(services, "rank_repo", fake_rank_repo)
    services.run_analysis("job-ok")

    with session_scope() as db:
        res_ok = db.get(Job, "job-ok")
        assert res_ok is not None
        assert res_ok.status == "done"
        assert res_ok.stage == "done"
        assert res_ok.model_name == "org__sample"
        assert res_ok.trained_at is not None
        feats = json.loads(res_ok.model_features_json or "[]")
        assert "file_age_days" not in feats
        risks = db.query(FileRisk).filter(FileRisk.job_id == "job-ok").order_by(FileRisk.rank).all()
        assert len(risks) == 12
        assert risks[0].risk_level == "high"
        assert risks[-1].risk_level == "low"
        # Reasons must never include 'decreases' items with abs(shap_value) < 0.05.
        stored_reasons = json.loads(risks[0].reasons_json)
        assert [r["feature"] for r in stored_reasons] == ["nloc", "churn"]
        assert all(
            r["direction"] != "decreases" or abs(r["shap_value"]) >= 0.05
            for r in stored_reasons
        )


def test_analyze_deduplicates_active_job(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two POST /analyze calls while a job is queued/running return the same job_id."""
    calls: list[str] = []
    monkeypatch.setattr(services, "run_analysis", lambda jid: calls.append(jid))

    first = api_client.post("/analyze", json={"repo_url": "https://github.com/psf/requests"})
    second = api_client.post("/analyze", json={"repo_url": "https://github.com/psf/requests"})
    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["job_id"] == second.json()["job_id"]
    assert len(calls) == 1

    # Also verify deduplication when job status is 'running'.
    with session_scope() as db:
        job = db.get(Job, first.json()["job_id"])
        assert job is not None
        job.status = "running"
        db.commit()

    third = api_client.post("/analyze", json={"repo_url": "https://github.com/psf/requests"})
    assert third.status_code == 202
    assert third.json()["job_id"] == first.json()["job_id"]
    assert len(calls) == 1


def test_clone_or_fetch_runs_fetch_on_existing_clone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing clone directory triggers git fetch --all --prune with CLONE_TIMEOUT_S."""
    recorded: list[tuple[list[str], Path | None, int | float | None]] = []

    def fake_run(args, cwd=None, timeout=None, **_kwargs):
        recorded.append((list(args), cwd, timeout))
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(services.subprocess, "run", fake_run)
    dest = tmp_path / "repos"
    existing = dest / "psf__requests"
    (existing / ".git").mkdir(parents=True, exist_ok=True)

    result_path = services._clone_or_fetch_repo("https://github.com/psf/requests", dest)
    assert result_path == existing
    assert len(recorded) == 1
    assert recorded[0][0] == ["git", "fetch", "--all", "--prune"]
    assert recorded[0][1] == existing
    assert recorded[0][2] == services.CLONE_TIMEOUT_S


def test_clone_timeout_fails_job_with_safe_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A simulated subprocess clone timeout fails the job with 'Cloning took too long.'."""
    configure_database("sqlite:///:memory:")
    with session_scope() as db:
        repo = Repo(url="https://github.com/org/slow", owner="org", name="slow")
        db.add(repo)
        db.commit()
        db.refresh(repo)
        db.add(Job(id="job-timeout", repo_id=repo.id, status="queued", stage="queued"))
        db.commit()

    monkeypatch.setattr(services, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(services, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(services, "FEATURES_DIR", tmp_path / "features")

    def raise_timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=["git", "clone"], timeout=services.CLONE_TIMEOUT_S)

    monkeypatch.setattr(services.subprocess, "run", raise_timeout)
    services.run_analysis("job-timeout")

    with session_scope() as db:
        job = db.get(Job, "job-timeout")
        assert job is not None
        assert job.status == "failed"
        assert job.error == "Cloning took too long."


def test_oversized_clone_and_failed_job_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized clone fails safely; any failed job deletes clone and dataset/cache files."""
    configure_database("sqlite:///:memory:")
    with session_scope() as db:
        repo = Repo(url="https://github.com/org/huge", owner="org", name="huge")
        db.add(repo)
        db.commit()
        db.refresh(repo)
        db.add(Job(id="job-huge", repo_id=repo.id, status="queued", stage="queued"))
        db.add(Job(id="job-clean", repo_id=repo.id, status="queued", stage="queued"))
        db.commit()

    repos_dir = tmp_path / "repos"
    cache_dir = tmp_path / "cache"
    features_dir = tmp_path / "features"
    monkeypatch.setattr(services, "REPOS_DIR", repos_dir)
    monkeypatch.setattr(services, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(services, "FEATURES_DIR", features_dir)
    monkeypatch.setattr(services, "MAX_REPO_MB", 1)

    clone_target = repos_dir / "org__huge"

    def fake_clone_huge(*_args, **_kwargs):
        (clone_target / ".git").mkdir(parents=True, exist_ok=True)
        (clone_target / "big.bin").write_bytes(b"x" * (2 * 1024 * 1024))
        return subprocess.CompletedProcess(["git", "clone"], 0, stdout="", stderr="")

    monkeypatch.setattr(services.subprocess, "run", fake_clone_huge)
    services.run_analysis("job-huge")

    with session_scope() as db:
        huge_job = db.get(Job, "job-huge")
        assert huge_job is not None
        assert huge_job.status == "failed"
        assert huge_job.error == "Repository is too large for this demo."
    assert not clone_target.exists()

    # Now verify a failure after dataset creation deletes clone + dataset/cache files.
    monkeypatch.setattr(services, "MAX_REPO_MB", 800)

    def fake_clone_small(*_args, **_kwargs):
        (clone_target / ".git").mkdir(parents=True, exist_ok=True)
        (clone_target / "mod.py").write_text("x = 1\n", encoding="utf-8")
        return subprocess.CompletedProcess(["git", "clone"], 0, stdout="", stderr="")

    monkeypatch.setattr(services.subprocess, "run", fake_clone_small)
    monkeypatch.setattr(services, "count_commits", lambda _p: 200)
    monkeypatch.setattr(
        services,
        "get_commit_date_range",
        lambda _p: (
            datetime(2020, 1, 1, tzinfo=timezone.utc),
            datetime(2023, 6, 1, tzinfo=timezone.utc),
        ),
    )

    def fake_build_dataset(**_kwargs) -> pd.DataFrame:
        cache_dir.mkdir(parents=True, exist_ok=True)
        features_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "org__huge__20230101.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        (features_dir / "org__huge_dataset.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        return pd.DataFrame([{"label": 0, "cutoff": "2023-01-01"}])

    monkeypatch.setattr(services, "build_dataset", fake_build_dataset)
    services.run_analysis("job-clean")

    with session_scope() as db:
        clean_job = db.get(Job, "job-clean")
        assert clean_job is not None
        assert clean_job.status == "failed"
        assert clean_job.error is not None and "not enough history" in clean_job.error.lower()
    assert not clone_target.exists()
    assert list(cache_dir.glob("org__huge*")) == []
    assert list(features_dir.glob("org__huge*")) == []


def test_job_timeout_fails_with_safe_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceeding JOB_TIMEOUT_S between stages fails with 'Analysis took too long.'."""
    configure_database("sqlite:///:memory:")
    with session_scope() as db:
        repo = Repo(url="https://github.com/org/longrun", owner="org", name="longrun")
        db.add(repo)
        db.commit()
        db.refresh(repo)
        db.add(Job(id="job-long", repo_id=repo.id, status="queued", stage="queued"))
        db.commit()

    monkeypatch.setattr(services, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(services, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(services, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(services, "JOB_TIMEOUT_S", 10)
    ticks = iter([0.0, 25.0])
    monkeypatch.setattr(services.time, "monotonic", lambda: next(ticks))

    def fake_clone(url: str, dest: Path) -> Path:
        p = dest / "org__longrun"
        (p / ".git").mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr(services, "_clone_or_fetch_repo", fake_clone)
    monkeypatch.setattr(services, "count_commits", lambda _p: 200)
    services.run_analysis("job-long")

    with session_scope() as db:
        job = db.get(Job, "job-long")
        assert job is not None
        assert job.status == "failed"
        assert job.error == "Analysis took too long."


def test_serialized_datetimes_end_with_z(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All schema datetimes serialize as UTC ISO 8601 strings ending with 'Z'."""

    def fake_run(job_id: str) -> None:
        with session_scope() as db:
            job = db.get(Job, job_id)
            assert job is not None
            job.status = "done"
            job.stage = "done"
            job.model_name = "psf__requests"
            # Store naive UTC timestamps as SQLite does.
            job.trained_at = datetime(2026, 12, 8, 10, 0, 0)
            job.finished_at = datetime(2026, 12, 8, 10, 5, 0)
            db.add(
                FileRisk(
                    job_id=job.id,
                    file_path="src/requests/models.py",
                    risk_score=0.9,
                    risk_percentile=100.0,
                    risk_level="high",
                    rank=1,
                    reasons_json="[]",
                    functions_json="[]",
                )
            )
            db.commit()

    monkeypatch.setattr(services, "run_analysis", fake_run)
    created = api_client.post("/analyze", json={"repo_url": "https://github.com/psf/requests"})
    job_id = created.json()["job_id"]

    job_json = api_client.get(f"/jobs/{job_id}").json()
    assert job_json["created_at"].endswith("Z")
    assert job_json["finished_at"].endswith("Z")
    assert job_json["trained_at"].endswith("Z")

    repos_json = api_client.get("/repos").json()
    assert repos_json[0]["created_at"].endswith("Z")
    repo_id = repos_json[0]["id"]

    risk_json = api_client.get(f"/repos/{repo_id}/risk").json()
    assert risk_json["trained_at"].endswith("Z")


def test_default_db_path_prefers_gitrisk_and_falls_back_to_legacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use data/gitrisk.db by default, but keep existing data/coderisk.db if new DB does not exist."""
    import backend.api.db as db_mod

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)

    # Fresh install -> data/gitrisk.db.
    assert db_mod.get_database_url() == "sqlite:///data/gitrisk.db"

    # Legacy DB present without new DB -> keeps legacy DB without deleting it.
    legacy = tmp_path / "data" / "coderisk.db"
    legacy.write_text("legacy", encoding="utf-8")
    assert db_mod.get_database_url() == "sqlite:///data/coderisk.db"
    assert legacy.exists()

    # Both exist -> prefers new data/gitrisk.db.
    new_db = tmp_path / "data" / "gitrisk.db"
    new_db.write_text("new", encoding="utf-8")
    assert db_mod.get_database_url() == "sqlite:///data/gitrisk.db"

