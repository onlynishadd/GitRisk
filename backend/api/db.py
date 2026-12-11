from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Iterator

from sqlalchemy import Boolean, DateTime, Engine, Float, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)

DEFAULT_DATABASE_URL = "sqlite:///data/gitrisk.db"
DEFAULT_DATABASE_PATH = Path("data/gitrisk.db")
LEGACY_DATABASE_PATH = Path("data/coderisk.db")


class Base(DeclarativeBase):
    """Base SQLAlchemy 2.0 declarative model."""


class Repo(Base):
    """Tracked GitHub repository analyzed by the service."""

    __tablename__ = "repos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    url: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    owner: Mapped[str] = mapped_column(String(128), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    local_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    jobs: Mapped[list[Job]] = relationship(back_populates="repo", cascade="all, delete-orphan")


class Job(Base):
    """Background analysis job tracking pipeline stages and trained model metadata."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    repo_id: Mapped[int] = mapped_column(ForeignKey("repos.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    stage: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    mode: Mapped[str] = mapped_column(String(16), nullable=False, default="model")
    mode_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    server_instance_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    model_features_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    trained_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    repo: Mapped[Repo] = relationship(back_populates="jobs")
    file_risks: Mapped[list[FileRisk]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
    )


class FileRisk(Base):
    """Ranked per-file risk score, percentile band, SHAP reasons, and top functions."""

    __tablename__ = "file_risks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), nullable=False, index=True)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_percentile: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    nloc: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reasons_json: Mapped[str] = mapped_column(Text, nullable=False)
    functions_json: Mapped[str] = mapped_column(Text, nullable=False)

    job: Mapped[Job] = relationship(back_populates="file_risks")


class AnalysisRun(Base):
    """Completed analysis run recorded per repository for cross-run rank comparisons."""

    __tablename__ = "analysis_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    repo_id: Mapped[int] = mapped_column(ForeignKey("repos.id"), nullable=False, index=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), unique=True, nullable=False)
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    files: Mapped[list[RunFile]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class RunFile(Base):
    """Per-file rank and risk percentile snapshot belonging to one AnalysisRun."""

    __tablename__ = "run_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("analysis_runs.id"), nullable=False, index=True)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    risk_percentile: Mapped[float] = mapped_column(Float, nullable=False)

    run: Mapped[AnalysisRun] = relationship(back_populates="files")


def get_database_url() -> str:
    """Return configured DATABASE_URL from environment or the default SQLite path."""
    configured = os.environ.get("DATABASE_URL")
    if configured:
        return configured
    if not DEFAULT_DATABASE_PATH.exists() and LEGACY_DATABASE_PATH.exists():
        logger.info(
            "Found existing %s without %s; continuing to use %s.",
            LEGACY_DATABASE_PATH,
            DEFAULT_DATABASE_PATH,
            LEGACY_DATABASE_PATH,
        )
        return f"sqlite:///{LEGACY_DATABASE_PATH.as_posix()}"
    return DEFAULT_DATABASE_URL


def _ensure_sqlite_dir(database_url: str) -> None:
    """Create parent directory for file-backed SQLite URLs if it does not exist."""
    if not database_url.startswith("sqlite:///"):
        return
    raw_path = database_url[len("sqlite:///") :].split("?", 1)[0]
    if not raw_path or raw_path == ":memory:":
        return
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


def build_engine(database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy 2.0 Engine for SQLite or another backend."""
    url = database_url or get_database_url()
    _ensure_sqlite_dir(url)
    kwargs: dict[str, object] = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if url in {"sqlite://", "sqlite:///:memory:"}:
            kwargs["poolclass"] = StaticPool
    return create_engine(url, **kwargs)


engine: Engine = build_engine()
SessionLocal: sessionmaker[Session] = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def _migrate_existing_schema(target_engine: Engine) -> None:
    """Safely add additive columns and backfill analysis_runs from completed jobs without losing data."""
    if not str(target_engine.url).startswith("sqlite"):
        return

    with target_engine.begin() as conn:
        job_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(jobs)")).fetchall()}
        if "cancel_requested" not in job_cols:
            conn.execute(text("ALTER TABLE jobs ADD COLUMN cancel_requested BOOLEAN NOT NULL DEFAULT 0"))
        if "server_instance_id" not in job_cols:
            conn.execute(text("ALTER TABLE jobs ADD COLUMN server_instance_id VARCHAR(64)"))
        if "mode" not in job_cols:
            conn.execute(text("ALTER TABLE jobs ADD COLUMN mode VARCHAR(16) NOT NULL DEFAULT 'model'"))
        if "mode_reason" not in job_cols:
            conn.execute(text("ALTER TABLE jobs ADD COLUMN mode_reason TEXT"))

        risk_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(file_risks)")).fetchall()}
        if "nloc" not in risk_cols:
            conn.execute(text("ALTER TABLE file_risks ADD COLUMN nloc INTEGER"))

        done_jobs = conn.execute(
            text(
                "SELECT j.id, j.repo_id, COALESCE(j.finished_at, j.trained_at, j.created_at) "
                "FROM jobs j "
                "WHERE j.status = 'done' "
                "AND NOT EXISTS (SELECT 1 FROM analysis_runs r WHERE r.job_id = j.id)"
            )
        ).fetchall()

        for job_id, repo_id, finished_at in done_jobs:
            res = conn.execute(
                text(
                    "INSERT INTO analysis_runs (repo_id, job_id, finished_at) "
                    "VALUES (:repo_id, :job_id, :finished_at)"
                ),
                {"repo_id": repo_id, "job_id": job_id, "finished_at": finished_at},
            )
            run_id = res.lastrowid
            risk_rows = conn.execute(
                text(
                    "SELECT file_path, rank, risk_percentile FROM file_risks WHERE job_id = :job_id"
                ),
                {"job_id": job_id},
            ).fetchall()
            if risk_rows:
                conn.execute(
                    text(
                        "INSERT INTO run_files (run_id, file_path, rank, risk_percentile) "
                        "VALUES (:run_id, :file_path, :rank, :risk_percentile)"
                    ),
                    [
                        {
                            "run_id": run_id,
                            "file_path": fp,
                            "rank": rk,
                            "risk_percentile": pct,
                        }
                        for fp, rk, pct in risk_rows
                    ],
                )


def configure_database(database_url: str | None = None) -> Engine:
    """Rebind the module engine and SessionLocal to a specific URL (used by tests)."""
    global engine, SessionLocal
    engine = build_engine(database_url)
    SessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    Base.metadata.create_all(bind=engine)
    _migrate_existing_schema(engine)
    return engine


def init_db(target_engine: Engine | None = None) -> None:
    """Ensure SQLite directory exists and create/migrate all database tables."""
    _ensure_sqlite_dir(get_database_url())
    resolved = target_engine or engine
    Base.metadata.create_all(bind=resolved)
    _migrate_existing_schema(resolved)


def get_db() -> Iterator[Session]:
    """FastAPI request dependency yielding a scoped SQLAlchemy Session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Context manager opening an independent session for background workers."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
