from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import logging
import subprocess
from pathlib import Path
import secrets
from typing import Any, AsyncIterator, Literal
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session
import uvicorn

from backend.api import services
from backend.api.config import (
    get_analyze_rate_limit_per_hour,
    get_client_ip_header,
    get_cors_origins,
    get_max_queue,
    get_other_rate_limit_per_minute,
    get_result_ttl_hours,
    is_public_mode,
    resolve_port,
)
from backend.api.db import AnalysisRun, FileRisk, Job, Repo, RunFile, get_db, init_db, session_scope
from backend.api.ratelimit import SlidingWindowRateLimiter, extract_client_ip, hash_client_id
from backend.api.schemas import (
    AnalyzeRequest,
    FileRiskOut,
    FunctionRiskOut,
    JobCreated,
    JobStatus,
    PrecheckResponse,
    PRRiskRequest,
    PRRiskResponse,
    ReasonOut,
    RepoSummaryOut,
    RiskResponse,
)
from backend.pipeline.ingest import parse_repo_url
from backend.pipeline.pr_risk import score_pull_request

logger = logging.getLogger(__name__)

MAX_ANALYZE_BODY_BYTES = 4096
CURRENT_INSTANCE_ID: str = str(uuid4())
rate_limiter = SlidingWindowRateLimiter()


def _utc_aware(dt: datetime | None) -> datetime | None:
    """Ensure datetime is timezone-aware UTC for safe arithmetic."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _compute_queue_position(db: Session, job: Job) -> int | None:
    """Return 1-based queue position when job is queued, or None otherwise."""
    if job.status != "queued":
        return None
    stmt = (
        select(Job.id)
        .where(Job.status == "queued")
        .order_by(Job.created_at.asc(), Job.id.asc())
    )
    if is_public_mode():
        stmt = stmt.where(Job.server_instance_id == CURRENT_INSTANCE_ID)
    queued_ids = db.scalars(stmt).all()
    try:
        return queued_ids.index(job.id) + 1
    except ValueError:
        return 1


def _cleanup_restart_artifacts() -> None:
    """Mark jobs left queued/running from an earlier process as lost and purge stale clones."""
    if not is_public_mode():
        return
    with session_scope() as db:
        stale_jobs = db.scalars(
            select(Job).where(
                Job.status.in_(("queued", "running")),
                (Job.server_instance_id.is_(None))
                | (Job.server_instance_id != CURRENT_INSTANCE_ID),
            )
        ).all()
        for stale in stale_jobs:
            stale.status = "lost"
        if stale_jobs:
            db.commit()
    services.purge_stale_clones(max_age_hours=6.0)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite schema and apply public-mode startup hygiene cleanly."""
    init_db()
    if is_public_mode():
        header_name = get_client_ip_header()
        logger.info("Public mode client identity source: %s", header_name or "socket peer")
        _cleanup_restart_artifacts()
    yield


class _DynamicCORSMiddleware:
    """Wrap Starlette CORSMiddleware using dynamic GITRISK_CORS_ORIGINS without credentials+*."""

    def __init__(self, app_asgi: Any) -> None:
        self.app_asgi = app_asgi
        self._cached_origins: tuple[str, ...] | None = None
        self._cached_mw: CORSMiddleware | None = None

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app_asgi(scope, receive, send)
            return
        origins = tuple(get_cors_origins())
        if self._cached_mw is None or origins != self._cached_origins:
            self._cached_origins = origins
            self._cached_mw = CORSMiddleware(
                self.app_asgi,
                allow_origins=list(origins),
                allow_credentials=False,
                allow_methods=["*"],
                allow_headers=["*"],
            )
        await self._cached_mw(scope, receive, send)


def _parse_precheck_repo_param(raw: str) -> tuple[str, str]:
    """Validate ?repo=owner/name or full https://github.com/owner/name via strict URL rules."""
    if not raw or not isinstance(raw, str):
        raise ValueError("Repository parameter is required.")
    if "://" in raw or raw.startswith(("http", "git@", "file:")):
        return parse_repo_url(raw)
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("Repository name must not contain whitespace or control characters.")
    if "/" not in raw:
        raise ValueError("Repository must be formatted as owner/name.")
    return parse_repo_url(f"https://github.com/{raw}")


def get_or_create_repo(db: Session, url: str, owner: str, name: str) -> Repo:
    """Return existing Repo row for url (case-insensitive) or insert and commit a new one."""
    existing = db.scalar(select(Repo).where(func.lower(Repo.url) == url.lower()))
    if existing is not None:
        return existing
    repo = Repo(url=url, owner=owner, name=name)
    db.add(repo)
    db.commit()
    db.refresh(repo)
    return repo


def _register_routes(application: FastAPI) -> None:
    """Register all HTTP routes and error handlers on application."""

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in API request: %s", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @application.get("/health")
    def health() -> dict[str, str]:
        """Fast liveness check with zero database or git work."""
        return {"status": "ok"}

    @application.get("/precheck", response_model=PrecheckResponse)
    def precheck(repo: str = Query(..., min_length=3)) -> PrecheckResponse:
        """Check GitHub metadata, language share, and commit span before queueing analysis."""
        try:
            owner, name = _parse_precheck_repo_param(repo)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            result = services.check_repo_eligibility(owner, name)
        except services.GitHubUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                headers={"Retry-After": "120"},
            ) from exc

        return PrecheckResponse(**result)

    @application.post("/analyze", response_model=JobCreated, status_code=202)
    def analyze(
        req: AnalyzeRequest,
        background: BackgroundTasks,
        db: Session = Depends(get_db),
    ) -> Any:
        """Validate repository URL, apply public-mode eligibility/guards/cache, queue job."""
        owner, name = parse_repo_url(req.repo_url)
        parsed_host = (urlparse(req.repo_url).hostname or "github.com").lower()
        canonical_url = f"https://{parsed_host}/{owner}/{name}"
        public_mode = is_public_mode()

        repo = get_or_create_repo(db, canonical_url, owner, name)

        if not req.force or public_mode:
            active_stmt = (
                select(Job)
                .where(Job.repo_id == repo.id, Job.status.in_(("queued", "running")))
                .order_by(desc(Job.created_at))
                .limit(1)
            )
            if public_mode:
                active_stmt = active_stmt.where(Job.server_instance_id == CURRENT_INSTANCE_ID)
            active_job = db.scalar(active_stmt)
            if active_job is not None:
                return JobCreated(
                    job_id=active_job.id,
                    queue_position=_compute_queue_position(db, active_job),
                    mode=active_job.mode,
                    mode_reason=active_job.mode_reason,
                )

        if public_mode:
            ttl_hours = get_result_ttl_hours()
            latest_done = db.scalar(
                select(Job)
                .where(Job.repo_id == repo.id, Job.status == "done")
                .order_by(desc(Job.finished_at), desc(Job.created_at))
                .limit(1)
            )
            if latest_done is not None and ttl_hours > 0:
                completed_at = _utc_aware(
                    latest_done.finished_at or latest_done.trained_at or latest_done.created_at
                )
                if completed_at is not None and (datetime.now(timezone.utc) - completed_at) < timedelta(
                    hours=ttl_hours
                ):
                    return JobCreated(
                        job_id=latest_done.id,
                        queue_position=None,
                        mode=latest_done.mode,
                        mode_reason=latest_done.mode_reason,
                    )

            if services.data_dir_exceeds_limit():
                raise HTTPException(
                    status_code=503,
                    detail="Server storage is full. Please try again later.",
                    headers={"Retry-After": "3600"},
                )

            queued_count = len(
                db.scalars(
                    select(Job.id).where(
                        Job.status == "queued",
                        Job.server_instance_id == CURRENT_INSTANCE_ID,
                    )
                ).all()
            )
            if queued_count >= get_max_queue():
                raise HTTPException(
                    status_code=503,
                    detail="Analysis queue is full. Please try again later.",
                    headers={"Retry-After": "60"},
                )

            job_mode = "model"
            job_mode_reason: str | None = None
            if parsed_host == "github.com":
                try:
                    eligibility = services.check_repo_eligibility(owner, name)
                except services.GitHubUnavailableError as exc:
                    raise HTTPException(
                        status_code=503,
                        detail=str(exc),
                        headers={"Retry-After": "120"},
                    ) from exc

                if eligibility["tier"] == "unsupported":
                    return JSONResponse(
                        status_code=422,
                        content={
                            "code": eligibility["codes"][0],
                            "message": eligibility["messages"][0],
                        },
                    )
                if eligibility["tier"] == "heuristic":
                    job_mode = "heuristic"
                    job_mode_reason = eligibility["messages"][0]
        else:
            job_mode = "model"
            job_mode_reason = None

        job = Job(
            id=str(uuid4()),
            repo_id=repo.id,
            status="queued",
            stage="queued",
            mode=job_mode,
            mode_reason=job_mode_reason,
            server_instance_id=CURRENT_INSTANCE_ID,
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        queue_pos = _compute_queue_position(db, job)
        background.add_task(services.run_analysis, job.id)
        return JobCreated(
            job_id=job.id,
            queue_position=queue_pos,
            mode=job.mode,
            mode_reason=job.mode_reason,
        )

    @application.post("/jobs/{job_id}/cancel", response_model=JobStatus)
    def cancel_job(job_id: str, db: Session = Depends(get_db)) -> JobStatus:
        """Cancel a queued or running job; returns 404 if unknown or 409 if already finished."""
        job = db.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
        if is_public_mode() and job.status in {"queued", "running", "lost"} and job.server_instance_id != CURRENT_INSTANCE_ID:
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
            queue_position=_compute_queue_position(db, job),
            mode=job.mode,
            mode_reason=job.mode_reason,
        )

    @application.get("/jobs/{job_id}", response_model=JobStatus)
    def get_job(job_id: str, db: Session = Depends(get_db)) -> JobStatus:
        """Return current status, stage, queue_position, and optional error/model metadata."""
        job = db.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
        if is_public_mode():
            if job.status == "lost" or (
                job.status in {"queued", "running"}
                and job.server_instance_id != CURRENT_INSTANCE_ID
            ):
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
            queue_position=_compute_queue_position(db, job),
            mode=job.mode,
            mode_reason=job.mode_reason,
        )

    @application.get("/repos", response_model=list[RepoSummaryOut])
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

    @application.get("/repos/{repo_id}/risk", response_model=RiskResponse)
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
            mode=latest_done.mode,
            mode_reason=latest_done.mode_reason,
            files=files_out,
        )

    @application.post("/pr-risk", response_model=PRRiskResponse)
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


def _require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Validate X-API-Key against GITRISK_API_KEY (falling back to CODERISK_API_KEY)."""
    import os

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
            timeout=services._effective_clone_timeout(),
        )

    if not _commit_exists(repo_path, head_sha) and pr_number is not None:
        subprocess.run(
            ["git", "fetch", "origin", f"pull/{pr_number}/head"],
            cwd=repo_path,
            capture_output=True,
            shell=False,
            timeout=services._effective_clone_timeout(),
        )


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application respecting GITRISK_PUBLIC_MODE."""
    public_mode = is_public_mode()
    application = FastAPI(
        title="GitRisk API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if public_mode else "/docs",
        redoc_url=None if public_mode else "/redoc",
        openapi_url=None if public_mode else "/openapi.json",
    )

    @application.middleware("http")
    async def public_guard_middleware(request: Request, call_next: Any) -> Any:
        if not is_public_mode():
            return await call_next(request)

        path = request.url.path
        if path in {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}:
            return JSONResponse(status_code=404, content={"detail": "Not found."})

        client_ip = extract_client_ip(
            request.client.host if request.client else None,
            dict(request.headers),
            get_client_ip_header(),
        )
        client_hash = hash_client_id(client_ip)
        is_analyze = request.method == "POST" and path == "/analyze"

        if is_analyze:
            content_len = request.headers.get("content-length")
            if content_len is not None:
                try:
                    if int(content_len) > MAX_ANALYZE_BODY_BYTES:
                        return JSONResponse(
                            status_code=413,
                            content={"detail": "Request body exceeds 4 KB limit."},
                        )
                except ValueError:
                    pass
            raw_body = await request.body()
            if len(raw_body) > MAX_ANALYZE_BODY_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request body exceeds 4 KB limit."},
                )

        bucket = "analyze" if is_analyze else "other"
        limit = get_analyze_rate_limit_per_hour() if is_analyze else get_other_rate_limit_per_minute()
        window_s = 3600 if is_analyze else 60
        allowed, retry_after = rate_limiter.check(bucket, client_ip, limit, window_s)
        if not allowed:
            logger.warning(
                "Rate limit exceeded: client=%s method=%s path=%s",
                client_hash,
                request.method,
                path,
            )
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={"detail": f"Rate limit exceeded. Try again in {retry_after} seconds."},
            )

        logger.debug("Request client=%s method=%s path=%s", client_hash, request.method, path)
        return await call_next(request)

    application.add_middleware(_DynamicCORSMiddleware)
    _register_routes(application)
    return application


app = create_app()


if __name__ == "__main__":
    uvicorn.run("backend.api.main:app", host="0.0.0.0", port=resolve_port())
