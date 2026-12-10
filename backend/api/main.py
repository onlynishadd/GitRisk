from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import secrets
import subprocess
from typing import AsyncIterator, Literal
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.api import services
from backend.api.db import AnalysisRun, FileRisk, Job, Repo, RunFile, get_db, init_db
from backend.api.schemas import (
    AnalyzeRequest,
    FileRiskOut,
    FunctionRiskOut,
    JobCreated,
    JobStatus,
    PRRiskRequest,
    PRRiskResponse,
    ReasonOut,
    RepoSummaryOut,
    RiskResponse,
)
from backend.pipeline.ingest import parse_repo_url
from backend.pipeline.pr_risk import score_pull_request


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite schema cleanly when the API starts."""
    init_db()
    yield


app = FastAPI(title="GitRisk API", version="0.1.0", lifespan=lifespan)

logger = logging.getLogger(__name__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_or_create_repo(db: Session, url: str, owner: str, name: str) -> Repo:
    """Return existing Repo row for url or insert and commit a new one."""
    existing = db.scalar(select(Repo).where(Repo.url == url))
    if existing is not None:
        return existing
    repo = Repo(url=url, owner=owner, name=name)
    db.add(repo)
    db.commit()
    db.refresh(repo)
    return repo


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/analyze", response_model=JobCreated, status_code=202)
def analyze(
    req: AnalyzeRequest,
    background: BackgroundTasks,
    db: Session = Depends(get_db),
) -> JobCreated:
    """Validate repository URL, queue a background analysis job, and return job_id."""
    owner, name = parse_repo_url(req.repo_url)
    canonical_url = f"https://github.com/{owner}/{name}"
    repo = get_or_create_repo(db, canonical_url, owner, name)

    if not req.force:
        active_job = db.scalar(
            select(Job)
            .where(Job.repo_id == repo.id, Job.status.in_(("queued", "running")))
            .order_by(desc(Job.created_at))
            .limit(1)
        )
        if active_job is not None:
            return JobCreated(job_id=active_job.id)

    job = Job(id=str(uuid4()), repo_id=repo.id, status="queued", stage="queued")
    db.add(job)
    db.commit()
    background.add_task(services.run_analysis, job.id)
    return JobCreated(job_id=job.id)


@app.post("/jobs/{job_id}/cancel", response_model=JobStatus)
def cancel_job(job_id: str, db: Session = Depends(get_db)) -> JobStatus:
    """Cancel a queued or running job; returns 404 if unknown or 409 if already finished."""
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")

    if job.status in {"done", "failed", "cancelled"}:
        raise HTTPException(
            status_code=409,
            detail=f"Job {job_id!r} cannot be cancelled because its status is {job.status!r}.",
        )

    job.cancel_requested = True
    if job.status == "queued":
        job.status = "cancelled"
        job.finished_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(job)
    services.request_job_cancel(job.id)

    features = json.loads(job.model_features_json) if job.model_features_json else None
    return JobStatus(
        job_id=job.id,
        repo_id=job.repo_id,
        status=job.status,
        stage=job.stage,
        error=job.error,
        model_name=job.model_name,
        features=features,
        trained_at=job.trained_at,
        created_at=job.created_at,
        finished_at=job.finished_at,
    )


@app.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str, db: Session = Depends(get_db)) -> JobStatus:
    """Return current status, stage, and optional error/model metadata for job_id."""
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
    features = json.loads(job.model_features_json) if job.model_features_json else None
    return JobStatus(
        job_id=job.id,
        repo_id=job.repo_id,
        status=job.status,
        stage=job.stage,
        error=job.error,
        model_name=job.model_name,
        features=features,
        trained_at=job.trained_at,
        created_at=job.created_at,
        finished_at=job.finished_at,
    )


@app.get("/repos", response_model=list[RepoSummaryOut])
def list_repos(db: Session = Depends(get_db)) -> list[RepoSummaryOut]:
    """List analyzed repositories paired with their latest completed job id."""
    repos = db.scalars(select(Repo).order_by(Repo.id)).all()
    summaries: list[RepoSummaryOut] = []
    for repo in repos:
        latest_done = db.scalar(
            select(Job)
            .where(Job.repo_id == repo.id, Job.status == "done")
            .order_by(desc(Job.finished_at), desc(Job.created_at))
            .limit(1)
        )
        summaries.append(
            RepoSummaryOut(
                id=repo.id,
                url=repo.url,
                owner=repo.owner,
                name=repo.name,
                latest_job_id=latest_done.id if latest_done is not None else None,
                created_at=repo.created_at,
            )
        )
    return summaries


@app.get("/repos/{repo_id}/risk", response_model=RiskResponse)
def get_repo_risk(
    repo_id: int,
    top: int = Query(50, ge=1, le=500),
    compare: Literal["previous"] | None = Query(default=None),
    db: Session = Depends(get_db),
) -> RiskResponse:
    """Return ranked file risks, reasons, top functions, and optional prior-run comparison."""
    repo = db.get(Repo, repo_id)
    if repo is None:
        raise HTTPException(status_code=404, detail=f"Repository {repo_id} not found.")

    latest_done = db.scalar(
        select(Job)
        .where(Job.repo_id == repo.id, Job.status == "done")
        .order_by(desc(Job.finished_at), desc(Job.created_at))
        .limit(1)
    )
    if latest_done is None:
        raise HTTPException(
            status_code=409,
            detail=f"Repository {repo_id} has no finished analysis job yet.",
        )

    risks = db.scalars(
        select(FileRisk)
        .where(FileRisk.job_id == latest_done.id)
        .order_by(FileRisk.rank.asc())
        .limit(top)
    ).all()

    previous_run_at: datetime | None = None
    prev_by_path: dict[str, tuple[int, float]] = {}
    if compare == "previous":
        runs = db.scalars(
            select(AnalysisRun)
            .where(AnalysisRun.repo_id == repo.id)
            .order_by(desc(AnalysisRun.finished_at), desc(AnalysisRun.id))
            .limit(2)
        ).all()
        if len(runs) >= 2:
            prev_run = runs[1]
            previous_run_at = prev_run.finished_at
            prev_files = db.scalars(
                select(RunFile).where(RunFile.run_id == prev_run.id)
            ).all()
            prev_by_path = {pf.file_path: (pf.rank, pf.risk_percentile) for pf in prev_files}
        else:
            # Fallback if a test inserted completed Job rows directly without AnalysisRun rows.
            done_jobs = db.scalars(
                select(Job)
                .where(Job.repo_id == repo.id, Job.status == "done")
                .order_by(desc(Job.finished_at), desc(Job.created_at))
                .limit(2)
            ).all()
            if len(done_jobs) >= 2:
                prev_job = done_jobs[1]
                previous_run_at = prev_job.finished_at or prev_job.trained_at or prev_job.created_at
                prev_files = db.scalars(
                    select(FileRisk).where(FileRisk.job_id == prev_job.id)
                ).all()
                prev_by_path = {pf.file_path: (pf.rank, pf.risk_percentile) for pf in prev_files}

    files_out = []
    for r in risks:
        prev_entry = prev_by_path.get(r.file_path) if previous_run_at is not None else None
        files_out.append(
            FileRiskOut(
                file_path=r.file_path,
                rank=r.rank,
                risk_score=r.risk_score,
                risk_percentile=r.risk_percentile,
                risk_level=r.risk_level,
                nloc=r.nloc,
                previous_percentile=prev_entry[1] if prev_entry is not None else None,
                previous_rank=prev_entry[0] if prev_entry is not None else None,
                reasons=[ReasonOut(**item) for item in json.loads(r.reasons_json)],
                functions=[FunctionRiskOut(**fn) for fn in json.loads(r.functions_json)],
            )
        )

    return RiskResponse(
        repo_id=repo.id,
        owner=repo.owner,
        name=repo.name,
        url=repo.url,
        job_id=latest_done.id,
        model_name=latest_done.model_name,
        trained_at=latest_done.trained_at,
        previous_run_at=previous_run_at,
        files=files_out,
    )


def _require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Validate X-API-Key against GITRISK_API_KEY (falling back to CODERISK_API_KEY)."""
    expected = os.environ.get("GITRISK_API_KEY", "")
    if not expected:
        legacy_expected = os.environ.get("CODERISK_API_KEY", "")
        if legacy_expected:
            logger.warning(
                "CODERISK_API_KEY is deprecated; please migrate to GITRISK_API_KEY."
            )
            expected = legacy_expected
    if not expected or not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _commit_exists(repo_path: Path, sha: str) -> bool:
    """Return True if sha resolves to a commit object in repo_path."""
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=repo_path,
        capture_output=True,
        shell=False,
    )
    return result.returncode == 0


def _fetch_pr_commits_if_needed(
    repo_path: Path,
    base_sha: str,
    head_sha: str,
    pr_number: int | None,
) -> None:
    """Fetch PR head ref when commits are not yet present in the local clone."""
    if _commit_exists(repo_path, base_sha) and _commit_exists(repo_path, head_sha):
        return

    if not _commit_exists(repo_path, base_sha):
        subprocess.run(
            ["git", "fetch", "--prune", "origin"],
            cwd=repo_path,
            capture_output=True,
            shell=False,
            timeout=services.CLONE_TIMEOUT_S,
        )

    if not _commit_exists(repo_path, head_sha) and pr_number is not None:
        subprocess.run(
            ["git", "fetch", "origin", f"pull/{pr_number}/head"],
            cwd=repo_path,
            capture_output=True,
            shell=False,
            timeout=services.CLONE_TIMEOUT_S,
        )


@app.post("/pr-risk", response_model=PRRiskResponse)
def pr_risk(
    req: PRRiskRequest,
    db: Session = Depends(get_db),
    _: None = Depends(_require_api_key),
) -> PRRiskResponse:
    """Score changed files in a pull request against the repository's saved model."""
    owner, name = parse_repo_url(req.repo_url)
    canonical_url = f"https://github.com/{owner}/{name}"
    repo = db.scalar(select(Repo).where(Repo.url == canonical_url))

    model_name = f"{owner}__{name}"
    if repo is not None:
        latest_done = db.scalar(
            select(Job)
            .where(Job.repo_id == repo.id, Job.status == "done")
            .order_by(desc(Job.finished_at), desc(Job.created_at))
            .limit(1)
        )
        if latest_done is not None and latest_done.model_name:
            model_name = latest_done.model_name

    model_path = services.MODELS_DIR / f"{model_name}.json"
    repo_path = (
        Path(repo.local_path)
        if (repo is not None and repo.local_path)
        else (services.REPOS_DIR / f"{owner}__{name}")
    )
    if not model_path.is_file() or not (repo_path / ".git").is_dir():
        raise HTTPException(status_code=409, detail="Analyse this repository first.")

    _fetch_pr_commits_if_needed(repo_path, req.base_sha, req.head_sha, req.pr_number)
    if not _commit_exists(repo_path, req.base_sha) or not _commit_exists(repo_path, req.head_sha):
        raise HTTPException(status_code=422, detail="Base or head commit SHA was not found in repository.")

    result = score_pull_request(
        repo_path=repo_path,
        base_sha=req.base_sha,
        head_sha=req.head_sha,
        model_name=model_name,
        models_dir=services.MODELS_DIR,
        reports_dir=services.REPORTS_DIR,
        cache_dir=services.CACHE_DIR,
    )
    return PRRiskResponse(**asdict(result))
