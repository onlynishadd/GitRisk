from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import stat
import subprocess
import threading
import time
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.db import AnalysisRun, FileRisk, Job, Repo, RunFile, session_scope
from backend.ml.explain import rank_repo
from backend.ml.train import (
    chronological_split,
    evaluate_holdout,
    fit_xgb,
    resolve_active_features,
    run_walk_forward,
    save_model_artifacts,
    summarize_walk_forward,
)
from backend.pipeline.dataset import build_dataset, make_cutoffs
from backend.pipeline.ingest import count_commits, get_commit_date_range, parse_repo_url

logger = logging.getLogger(__name__)

# Dataset configuration matching the evaluated pipeline parameters.
LOOKBACK: int = 180
WINDOW: int = 90
STEP: int = 90

MIN_CUTOFFS: int = 8
MIN_POSITIVE_ROWS: int = 30
MAX_REPO_COMMITS: int = 20_000
MIN_REPO_COMMITS: int = 100
MAX_STORED_FILES: int = 100
MIN_DECREASE_SHAP_ABS: float = 0.05

# Execution limits.
CLONE_TIMEOUT_S: int = 600
JOB_TIMEOUT_S: int = 1500
MAX_REPO_MB: int = 800

REPOS_DIR: Path = Path("data/repos")
CACHE_DIR: Path = Path("data/features/cache")
FEATURES_DIR: Path = Path("data/features")
MODELS_DIR: Path = Path("data/models")
REPORTS_DIR: Path = Path("data/reports")

_slots = threading.Semaphore(2)
_cancel_lock = threading.Lock()
_active_cancels: dict[str, threading.Event] = {}
_active_procs: dict[str, set[subprocess.Popen[Any]]] = {}
_job_local = threading.local()
_ORIG_SUBPROCESS_RUN = subprocess.run


class UserFacingError(Exception):
    """Domain validation failure safe to expose directly in job.error."""


class JobCancelledError(Exception):
    """Raised when an active analysis job is cancelled by the user."""


def _register_cancel_event(job_id: str) -> threading.Event:
    """Register and return a cancellation Event for job_id."""
    with _cancel_lock:
        ev = _active_cancels.get(job_id)
        if ev is None:
            ev = threading.Event()
            _active_cancels[job_id] = ev
        return ev


def _unregister_cancel_state(job_id: str) -> None:
    """Clean up per-job cancellation Event and subprocess tracking."""
    with _cancel_lock:
        _active_cancels.pop(job_id, None)
        _active_procs.pop(job_id, None)


def _register_job_proc(job_id: str, proc: subprocess.Popen[Any] | None) -> None:
    """Register or clear the active subprocess associated with job_id."""
    with _cancel_lock:
        if proc is None:
            _active_procs.pop(job_id, None)
        else:
            _active_procs.setdefault(job_id, set()).add(proc)


def request_job_cancel(job_id: str) -> None:
    """Signal cancellation for job_id and terminate any running child subprocesses."""
    with _cancel_lock:
        ev = _active_cancels.setdefault(job_id, threading.Event())
        ev.set()
        procs = list(_active_procs.get(job_id, ()))

    for proc in procs:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def _is_job_cancelled(db: Session, job: Job, cancel_event: threading.Event) -> bool:
    """Check in-memory Event and DB cancel_requested flag for job."""
    if cancel_event.is_set():
        return True
    try:
        db.expire(job, ["status", "cancel_requested"])
        return bool(job.cancel_requested or job.status == "cancelled")
    except Exception:
        return cancel_event.is_set()


def _raise_if_cancelled(db: Session, job: Job, cancel_event: threading.Event) -> None:
    """Raise JobCancelledError if job has been cancelled."""
    if _is_job_cancelled(db, job, cancel_event):
        cancel_event.set()
        raise JobCancelledError("Analysis cancelled by user.")


def set_stage(db: Session, job: Job, status: str, stage: str) -> None:
    """Update job status and pipeline stage and commit immediately for pollers."""
    job.status = status
    job.stage = stage
    db.commit()


def fail_job(db: Session, job: Job, message: str) -> None:
    """Mark job as failed with a short, sanitized error message."""
    job.status = "failed"
    job.error = message
    job.finished_at = datetime.now(timezone.utc)
    db.commit()


def _handle_remove_readonly(func: Any, path: str, _exc: Any) -> None:
    """Clear read-only attributes (e.g. Windows git packfiles) and retry removal."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _remove_tree(path: Path | None) -> None:
    """Delete a directory tree cleanly if it exists."""
    if path is not None and path.exists():
        shutil.rmtree(path, onerror=_handle_remove_readonly)


def _directory_size_bytes(path: Path) -> int:
    """Return total byte size of all regular files inside path."""
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _cleanup_failed_artifacts(
    repo: Repo,
    repo_path: Path | None,
    *,
    remove_models: bool = False,
) -> None:
    """Remove any partial clone and dataset/cache files (and optional model files) for a job."""
    target_clone = repo_path or (REPOS_DIR / f"{repo.owner}__{repo.name}")
    _remove_tree(target_clone)
    repo.local_path = None

    repo_prefix = f"{repo.owner}__{repo.name}"
    for directory in (CACHE_DIR, FEATURES_DIR):
        if not directory.is_dir():
            continue
        for item in directory.glob(f"{repo_prefix}*"):
            if item.is_file():
                item.unlink(missing_ok=True)
            elif item.is_dir():
                _remove_tree(item)

    if remove_models and MODELS_DIR.is_dir():
        for item in MODELS_DIR.glob(f"{repo_prefix}*"):
            if item.is_file():
                item.unlink(missing_ok=True)


def _check_job_timeout(start_monotonic: float) -> None:
    """Raise UserFacingError if elapsed job runtime exceeds JOB_TIMEOUT_S."""
    if (time.monotonic() - start_monotonic) > JOB_TIMEOUT_S:
        raise UserFacingError("Analysis took too long.")


def _clone_or_fetch_repo(
    repo_url: str,
    dest_dir: Path,
) -> Path:
    """Clone repo into dest_dir/<owner>__<repo> or fetch updates if already cloned."""
    owner, name = parse_repo_url(repo_url)
    target = dest_dir / f"{owner}__{name}"
    canonical_url = f"https://github.com/{owner}/{name}.git"

    if (target / ".git").is_dir():
        args = ["git", "fetch", "--all", "--prune"]
        cwd: Path | None = target
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)
        args = ["git", "clone", canonical_url, str(target)]
        cwd = None

    job_id: str | None = getattr(_job_local, "job_id", None)
    cancel_event: threading.Event | None = getattr(_job_local, "cancel_event", None)

    # Preserve compatibility when tests monkeypatch services.subprocess.run directly.
    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        try:
            result = subprocess.run(
                args,
                cwd=cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                timeout=CLONE_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as exc:
            raise UserFacingError("Cloning took too long.") from exc
        if result.returncode != 0:
            stderr = result.stderr.strip() or "(no stderr)"
            raise RuntimeError(f"{' '.join(args)} failed (exit {result.returncode}): {stderr}")
        return target

    proc = subprocess.Popen(
        args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
    )
    if job_id is not None:
        _register_job_proc(job_id, proc)

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain(stream: Any, bucket: list[bytes]) -> None:
        if stream is not None:
            bucket.append(stream.read())

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    clone_deadline = time.time() + CLONE_TIMEOUT_S
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
                raise JobCancelledError("Analysis cancelled during cloning.")
            if time.time() > clone_deadline:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
                raise UserFacingError("Cloning took too long.")
            time.sleep(0.05)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
    finally:
        if job_id is not None:
            _register_job_proc(job_id, None)

    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Analysis cancelled during cloning.")

    if proc.returncode != 0:
        stderr = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip() or "(no stderr)"
        raise RuntimeError(f"{' '.join(args)} failed (exit {proc.returncode}): {stderr}")

    return target


def filter_reasons_for_api(
    reasons: list[dict[str, Any]],
    min_decrease_abs: float = MIN_DECREASE_SHAP_ABS,
) -> list[dict[str, Any]]:
    """Keep all risk-increasing reasons and decreases only when |shap_value| >= threshold."""
    kept: list[dict[str, Any]] = []
    for reason in reasons:
        if reason.get("direction") == "decreases":
            if abs(float(reason.get("shap_value", 0.0))) < min_decrease_abs:
                continue
        kept.append(reason)
    return kept


def compute_risk_band(rank: int, total_files: int) -> tuple[float, str]:
    """Convert 1-based file rank into within-repo percentile and high/medium/low band."""
    if total_files <= 1:
        percentile = 100.0
    else:
        percentile = round(((total_files - rank) / (total_files - 1)) * 100.0, 2)

    if percentile >= 90.0:
        level = "high"
    elif percentile >= 70.0:
        level = "medium"
    else:
        level = "low"
    return percentile, level


def _train_repo_model(
    dataset_df: pd.DataFrame,
    model_name: str,
    models_dir: Path,
    *,
    cancel_check: Any = None,
) -> tuple[list[str], datetime]:
    """Train per-repo xgboost_small without file_age_days and promote artifacts atomically."""
    active_features = resolve_active_features("file_age_days")
    unique_cutoffs = sorted(
        dataset_df["cutoff"].astype(str).unique(),
        key=lambda c: pd.Timestamp(c),
    )

    train_df, test_df = chronological_split(
        dataset_df,
        n_test_cutoffs="auto",
        window_days=WINDOW,
        min_test_positives=MIN_POSITIVE_ROWS,
    )
    holdout_df = evaluate_holdout(
        train_df,
        test_df,
        window_days=WINDOW,
        feature_names=active_features,
    )

    wf_min_train = min(8, max(2, len(unique_cutoffs) - 2))
    folds_df, pooled_df = run_walk_forward(
        dataset_df,
        min_train_cutoffs=wf_min_train,
        window_days=WINDOW,
        feature_names=active_features,
    )
    wf_summary, wf_support = summarize_walk_forward(folds_df, pooled_df)

    final_model = fit_xgb(
        dataset_df,
        variant="xgboost_small",
        feature_names=active_features,
    )
    if cancel_check is not None and cancel_check():
        raise JobCancelledError("Analysis cancelled before saving model.")

    staging_dir = models_dir / f".staging_{model_name}_{os.getpid()}_{threading.get_ident()}"
    try:
        staged_model, staged_meta = save_model_artifacts(
            model=final_model,
            df=dataset_df,
            holdout_df=holdout_df,
            wf_summary=wf_summary,
            wf_support=wf_support,
            model_dir=staging_dir,
            name=model_name,
            model_variant="xgboost_small",
            feature_names=active_features,
        )
        if cancel_check is not None and cancel_check():
            raise JobCancelledError("Analysis cancelled before committing model artifacts.")
        models_dir.mkdir(parents=True, exist_ok=True)
        os.replace(staged_model, models_dir / f"{model_name}.json")
        os.replace(staged_meta, models_dir / f"{model_name}_meta.json")
    finally:
        _remove_tree(staging_dir)

    return active_features, datetime.now(timezone.utc)


def _store_file_risks(
    db: Session,
    job: Job,
    all_ranked: list[dict[str, Any]],
    *,
    finished_at: datetime | None = None,
    cancel_check: Any = None,
) -> None:
    """Persist top MAX_STORED_FILES ranked files and an AnalysisRun snapshot atomically."""
    total_files = len(all_ranked)
    done_at = finished_at or datetime.now(timezone.utc)
    db.query(FileRisk).filter(FileRisk.job_id == job.id).delete()
    run = AnalysisRun(repo_id=job.repo_id, job_id=job.id, finished_at=done_at)
    db.add(run)
    db.flush()

    for item in all_ranked[:MAX_STORED_FILES]:
        rank = int(item["rank"])
        percentile, level = compute_risk_band(rank, total_files)
        filtered_reasons = filter_reasons_for_api(list(item["reasons"]))
        raw_nloc = item.get("nloc")
        nloc_val = int(raw_nloc) if raw_nloc is not None else None
        file_path = str(item["file_path"])
        db.add(
            FileRisk(
                job_id=job.id,
                file_path=file_path,
                risk_score=float(item["risk_score"]),
                risk_percentile=percentile,
                risk_level=level,
                rank=rank,
                nloc=nloc_val,
                reasons_json=json.dumps(filtered_reasons),
                functions_json=json.dumps(item["functions"]),
            )
        )
        db.add(
            RunFile(
                run_id=run.id,
                file_path=file_path,
                rank=rank,
                risk_percentile=percentile,
            )
        )

    db.flush()
    if cancel_check is not None and cancel_check():
        db.rollback()
        raise JobCancelledError("Analysis cancelled before committing results.")
    job.finished_at = done_at
    job.status = "done"
    job.stage = "done"
    db.commit()


def run_analysis(job_id: str) -> None:
    """Execute ingest -> dataset -> train -> rank for job_id in a fresh DB session."""
    cancel_event = _register_cancel_event(job_id)
    try:
        with _slots:
            with session_scope() as db:
                job = db.get(Job, job_id)
                if job is None:
                    logger.warning("run_analysis invoked with unknown job_id=%s", job_id)
                    return
                repo = db.get(Repo, job.repo_id)
                if repo is None:
                    fail_job(db, job, "Repository record not found.")
                    return

                has_prior_done = (
                    db.scalar(
                        select(Job.id)
                        .where(Job.repo_id == repo.id, Job.status == "done", Job.id != job.id)
                        .limit(1)
                    )
                    is not None
                )
                started_at = time.monotonic()
                repo_path: Path | None = REPOS_DIR / f"{repo.owner}__{repo.name}"
                _job_local.job_id = job_id
                _job_local.cancel_event = cancel_event
                try:
                    _raise_if_cancelled(db, job, cancel_event)

                    # 1. Clone or fetch updates inside the existing clone directory.
                    set_stage(db, job, "running", "cloning")
                    repo_path = _clone_or_fetch_repo(repo.url, REPOS_DIR)
                    _raise_if_cancelled(db, job, cancel_event)

                    size_bytes = _directory_size_bytes(repo_path)
                    if size_bytes > MAX_REPO_MB * 1024 * 1024:
                        _remove_tree(repo_path)
                        raise UserFacingError("Repository is too large for this demo.")
                    repo.local_path = str(repo_path)
                    db.commit()

                    # 2. Enforce commit-count and date-range history bounds before building dataset.
                    _check_job_timeout(started_at)
                    _raise_if_cancelled(db, job, cancel_event)
                    set_stage(db, job, "running", "checking_history")
                    n_commits = count_commits(repo_path)
                    if n_commits > MAX_REPO_COMMITS:
                        raise UserFacingError(
                            f"Repository has {n_commits} commits (maximum supported is {MAX_REPO_COMMITS})."
                        )
                    if n_commits < MIN_REPO_COMMITS:
                        raise UserFacingError(
                            f"not enough history: repository has {n_commits} commits (minimum {MIN_REPO_COMMITS} required)."
                        )

                    first_date, last_date = get_commit_date_range(repo_path)
                    cutoffs = make_cutoffs(
                        first_date=first_date,
                        last_date=last_date,
                        lookback_days=LOOKBACK,
                        window_days=WINDOW,
                        step_days=STEP,
                    )
                    if len(cutoffs) < MIN_CUTOFFS:
                        raise UserFacingError(
                            f"not enough history: only {len(cutoffs)} cutoffs available (minimum {MIN_CUTOFFS} required)."
                        )

                    _check_job_timeout(started_at)
                    _raise_if_cancelled(db, job, cancel_event)

                    # 3. Build sliding-window dataset (LOOKBACK=180, WINDOW=90, STEP=90).
                    set_stage(db, job, "running", "building_dataset")
                    dataset_df = build_dataset(
                        repo_path=repo_path,
                        cutoffs=cutoffs,
                        lookback_days=LOOKBACK,
                        window_days=WINDOW,
                        cache_dir=CACHE_DIR,
                        cancel_check=lambda: _is_job_cancelled(db, job, cancel_event),
                        on_process=lambda proc: _register_job_proc(job_id, proc),
                    )
                    _raise_if_cancelled(db, job, cancel_event)

                    # 4. Require minimum positive defect labels before training.
                    n_positives = int(dataset_df["label"].sum()) if not dataset_df.empty else 0
                    if n_positives < MIN_POSITIVE_ROWS or dataset_df["label"].nunique() < 2:
                        raise UserFacingError(
                            f"not enough history: only {n_positives} positive bug-fix rows (minimum {MIN_POSITIVE_ROWS} required)."
                        )

                    _check_job_timeout(started_at)
                    _raise_if_cancelled(db, job, cancel_event)

                    # 5. Train per-repo xgboost_small without file_age_days and record metadata.
                    set_stage(db, job, "running", "training")
                    model_name = f"{repo.owner}__{repo.name}"
                    active_features, trained_at = _train_repo_model(
                        dataset_df=dataset_df,
                        model_name=model_name,
                        models_dir=MODELS_DIR,
                        cancel_check=lambda: _is_job_cancelled(db, job, cancel_event),
                    )
                    _raise_if_cancelled(db, job, cancel_event)

                    if (repo_path / ".git").is_dir():
                        from backend.pipeline.ingest import run_git
                        from backend.pipeline.pr_risk import train_jit_model_at_base

                        try:
                            head_sha = run_git(["rev-parse", "--verify", "HEAD"], cwd=repo_path)
                            train_jit_model_at_base(
                                repo_path=repo_path,
                                base_sha=head_sha,
                                model_name=model_name,
                                models_dir=MODELS_DIR,
                                cache_dir=CACHE_DIR,
                                dataset_df=dataset_df,
                            )
                        except Exception as exc:
                            logger.warning("Skipping optional JIT model training for %s: %s", model_name, exc)

                    _raise_if_cancelled(db, job, cancel_event)
                    job.model_name = model_name
                    job.model_features_json = json.dumps(active_features)
                    job.trained_at = trained_at
                    db.commit()

                    _check_job_timeout(started_at)
                    _raise_if_cancelled(db, job, cancel_event)

                    # 6. Rank repository files at current time and persist top 100 + run snapshot.
                    set_stage(db, job, "running", "ranking")
                    all_ranked = rank_repo(
                        repo_path=repo_path,
                        name=model_name,
                        cutoff=None,
                        top_n=100_000,
                        models_dir=MODELS_DIR,
                        reports_dir=REPORTS_DIR,
                    )
                    _raise_if_cancelled(db, job, cancel_event)
                    finished_at = datetime.now(timezone.utc)
                    _store_file_risks(
                        db,
                        job,
                        all_ranked,
                        finished_at=finished_at,
                        cancel_check=lambda: _is_job_cancelled(db, job, cancel_event),
                    )
                except (JobCancelledError, InterruptedError):
                    db.rollback()
                    job_rec = db.get(Job, job_id)
                    repo_rec = db.get(Repo, job.repo_id)
                    if job_rec is not None:
                        db.query(FileRisk).filter(FileRisk.job_id == job_rec.id).delete()
                        job_rec.status = "cancelled"
                        job_rec.error = None
                        job_rec.finished_at = datetime.now(timezone.utc)
                    if repo_rec is not None and not has_prior_done:
                        _cleanup_failed_artifacts(repo_rec, repo_path, remove_models=True)
                    db.commit()
                except UserFacingError as exc:
                    db.rollback()
                    job_rec = db.get(Job, job_id)
                    repo_rec = db.get(Repo, job.repo_id)
                    if repo_rec is not None and not has_prior_done:
                        _cleanup_failed_artifacts(repo_rec, repo_path)
                    if job_rec is not None:
                        fail_job(db, job_rec, str(exc))
                except Exception:
                    logger.exception("analysis failed for job %s", job_id)
                    db.rollback()
                    job_rec = db.get(Job, job_id)
                    repo_rec = db.get(Repo, job.repo_id)
                    if repo_rec is not None and not has_prior_done:
                        _cleanup_failed_artifacts(repo_rec, repo_path)
                    if job_rec is not None:
                        fail_job(db, job_rec, "Analysis failed. Check the server logs.")
    finally:
        _job_local.job_id = None
        _job_local.cancel_event = None
        _unregister_cancel_state(job_id)
