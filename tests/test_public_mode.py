from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Iterator
import urllib.error

from fastapi.testclient import TestClient
import pytest

from backend.api import main as api_main
from backend.api import services
from backend.api.config import resolve_port
from backend.api.db import Job, Repo, configure_database, session_scope
from backend.api.ratelimit import extract_client_ip, hash_client_id
from backend.pipeline.ingest import parse_repo_url


@pytest.fixture()
def public_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Spin up an isolated public-mode FastAPI TestClient with fake clock and tmp storage."""
    monkeypatch.setenv("GITRISK_PUBLIC_MODE", "1")
    monkeypatch.delenv("GITRISK_CLIENT_IP_HEADER", raising=False)
    monkeypatch.delenv("GITRISK_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("GITRISK_ALLOWED_HOSTS", raising=False)

    monkeypatch.setattr(services, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(services, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(services, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(services, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(services, "REPORTS_DIR", tmp_path / "reports")

    db_path = tmp_path / "gitrisk.db"
    configure_database(f"sqlite:///{db_path}")

    clock = [1000.0]
    api_main.rate_limiter.reset()
    api_main.rate_limiter.set_clock(lambda: clock[0])
    services.reset_github_meta_cache()
    services.set_meta_clock(lambda: clock[0])

    app = api_main.create_app()
    with TestClient(app) as client:
        client.fake_clock = clock  # type: ignore[attr-defined]
        yield client

    api_main.rate_limiter.reset()
    api_main.rate_limiter.set_clock(None)
    services.reset_github_meta_cache()
    services.set_meta_clock(None)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://github.com.evil.com/a/b",
        "https://evil.com/github.com/a/b",
        "https://user:pw@github.com/a/b",
        "git@github.com:a/b",
        "file:///etc/passwd",
        "https://github.com/a/b;rm -rf /",
        "https://github.com/--upload-pack=x/b",
        "https://github.com/a/b?x=1",
        "https://github.com/a/b/tree/main",
        "http://github.com/a/b",
        "https://github.com/a/..",
        "https://github.com/psf/re\u0440os",  # Cyrillic look-alike
    ],
)
def test_public_url_validation_rejects_table(
    public_client: TestClient,
    bad_url: str,
) -> None:
    """All disallowed/malicious/spoofed URLs fail with 422."""
    resp = public_client.post("/analyze", json={"repo_url": bad_url})
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "good_url",
    [
        "https://github.com/psf/requests",
        "https://github.com/psf/requests.git",
        "https://github.com/psf/requests/",
    ],
)
def test_public_url_validation_accepts_expected_forms(
    public_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    good_url: str,
) -> None:
    """Canonical GitHub HTTPS URLs with optional .git and trailing slash are accepted and deduped."""
    monkeypatch.setattr(
        services,
        "check_repo_eligibility",
        lambda *_a, **_kw: {"tier": "model", "codes": ["eligible"], "messages": [], "stats": {}},
    )
    monkeypatch.setattr(services, "run_analysis", lambda _job_id: None)

    resp = public_client.post("/analyze", json={"repo_url": good_url})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert parse_repo_url(good_url) == ("psf", "requests")

    # Canonical case-insensitive dedupe returns the active job_id.
    resp2 = public_client.post("/analyze", json={"repo_url": "https://github.com/PSF/Requests"})
    assert resp2.status_code == 202
    assert resp2.json()["job_id"] == job_id


def test_unknown_json_fields_and_oversized_body_rejected(public_client: TestClient) -> None:
    """Unknown JSON keys yield 422 and request bodies over 4 KB yield 413."""
    resp_extra = public_client.post(
        "/analyze",
        json={"repo_url": "https://github.com/psf/requests", "unexpected": True},
    )
    assert resp_extra.status_code == 422

    big_payload = json.dumps(
        {"repo_url": "https://github.com/psf/requests", "padding": "x" * 5000}
    )
    resp_big = public_client.post(
        "/analyze",
        content=big_payload.encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert resp_big.status_code == 413


def test_git_clone_uses_end_of_options_no_credentials_and_maps_private_to_422(
    public_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """git clone invokes '--' before URL, disables credential prompts, and maps private/missing repos cleanly."""
    recorded: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(args, env=None, **_kwargs):
        recorded.append((list(args), dict(env or {})))
        return subprocess.CompletedProcess(
            args,
            128,
            stdout="",
            stderr="fatal: could not read Username for 'https://github.com': terminal prompts disabled",
        )

    monkeypatch.setattr(services.subprocess, "run", fake_run)
    with pytest.raises(services.UserFacingError, match="Repository not found or not public"):
        services._clone_or_fetch_repo("https://github.com/org/private", tmp_path / "repos")

    assert len(recorded) == 1
    cmd, env = recorded[0]
    assert "-c" in cmd and "credential.helper=" in cmd
    assert "--no-tags" in cmd and "--single-branch" in cmd
    dash_idx = cmd.index("--")
    assert cmd[dash_idx + 1] == "https://github.com/org/private.git"
    assert env.get("GIT_TERMINAL_PROMPT") == "0"

    # Also test pre-check 404 maps straight to 422 {code, message} on POST /analyze.
    def fake_urlopen(*_a, **_kw):
        raise urllib.error.HTTPError("https://api.github.com", 404, "Not Found", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(services.urllib.request, "urlopen", fake_urlopen)
    resp = public_client.post("/analyze", json={"repo_url": "https://github.com/org/private"})
    assert resp.status_code == 422
    assert resp.json() == {
        "code": "not_found",
        "message": "Repository not found or not public.",
    }


def test_rate_limit_header_identity_and_hashed_logging(
    public_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sliding-window limits enforce 5/hr on POST /analyze and 60/min elsewhere with IP header & hashed logs."""
    monkeypatch.setenv("GITRISK_CLIENT_IP_HEADER", "X-Forwarded-For")
    monkeypatch.setenv("GITRISK_MAX_QUEUE", "20")
    monkeypatch.setattr(
        services,
        "check_repo_eligibility",
        lambda *_a, **_kw: {"tier": "model", "codes": ["eligible"], "messages": [], "stats": {}},
    )
    monkeypatch.setattr(services, "run_analysis", lambda _job_id: None)
    clock: list[float] = public_client.fake_clock  # type: ignore[attr-defined]

    # Verify last comma-separated header value extraction.
    assert extract_client_ip("10.0.0.1", {"X-Forwarded-For": "1.1.1.1, 198.51.100.77"}, "X-Forwarded-For") == "198.51.100.77"
    assert extract_client_ip("10.0.0.1", {}, None) == "10.0.0.1"
    expected_hash = hashlib.sha256(b"198.51.100.77").hexdigest()[:8]
    assert hash_client_id("198.51.100.77") == expected_hash

    with caplog.at_level(logging.WARNING):
        for i in range(5):
            r = public_client.post(
                "/analyze",
                json={"repo_url": f"https://github.com/org/repo{i}"},
                headers={"X-Forwarded-For": "203.0.113.1, 198.51.100.77"},
            )
            assert r.status_code == 202

        blocked = public_client.post(
            "/analyze",
            json={"repo_url": "https://github.com/org/repo5"},
            # Spoofed first hop differs, but last hop matches 198.51.100.77 -> still rate-limited.
            headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.77"},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1

    # Raw IP must never appear in logs; only its 8-char sha256 prefix may appear.
    assert "198.51.100.77" not in caplog.text
    assert expected_hash in caplog.text

    # Separate client IP still works.
    other_client = public_client.post(
        "/analyze",
        json={"repo_url": "https://github.com/org/repo6"},
        headers={"X-Forwarded-For": "192.0.2.55"},
    )
    assert other_client.status_code == 202

    # Advancing clock past 1 hour resets POST /analyze window.
    clock[0] += 3601.0
    after_hour = public_client.post(
        "/analyze",
        json={"repo_url": "https://github.com/org/repo7"},
        headers={"X-Forwarded-For": "198.51.100.77"},
    )
    assert after_hour.status_code == 202

    # Non-analyze routes: 60/min allowed, 61st -> 429.
    for _ in range(60):
        ok = public_client.get("/health", headers={"X-Forwarded-For": "198.51.100.99"})
        assert ok.status_code == 200
    over = public_client.get("/health", headers={"X-Forwarded-For": "198.51.100.99"})
    assert over.status_code == 429
    assert "Retry-After" in over.headers

    clock[0] += 61.0
    recovered = public_client.get("/health", headers={"X-Forwarded-For": "198.51.100.99"})
    assert recovered.status_code == 200


def test_queue_full_and_queue_position(
    public_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queue reports 1-based queue_position when queued and returns 503 + Retry-After when full."""
    monkeypatch.setenv("GITRISK_MAX_QUEUE", "2")
    monkeypatch.setattr(
        services,
        "check_repo_eligibility",
        lambda *_a, **_kw: {"tier": "model", "codes": ["eligible"], "messages": [], "stats": {}},
    )
    monkeypatch.setattr(services, "run_analysis", lambda _job_id: None)

    r1 = public_client.post("/analyze", json={"repo_url": "https://github.com/org/one"})
    r2 = public_client.post("/analyze", json={"repo_url": "https://github.com/org/two"})
    assert r1.status_code == 202 and r1.json()["queue_position"] == 1
    assert r2.status_code == 202 and r2.json()["queue_position"] == 2

    s1 = public_client.get(f"/jobs/{r1.json()['job_id']}").json()
    s2 = public_client.get(f"/jobs/{r2.json()['job_id']}").json()
    assert s1["status"] == "queued" and s1["queue_position"] == 1
    assert s2["status"] == "queued" and s2["queue_position"] == 2

    r3 = public_client.post("/analyze", json={"repo_url": "https://github.com/org/three"})
    assert r3.status_code == 503
    assert int(r3.headers["Retry-After"]) >= 1


def test_github_api_size_cap_cached_and_fallback(
    public_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GitHub API repo size > 100 MB yields 422 {code: too_large}, is negative-cached 24h, and errors yield 503."""
    monkeypatch.setenv("GITRISK_ANALYZE_RATE_LIMIT", "20")
    calls = 0

    class FakeResp:
        status = 200
        headers: dict[str, str] = {}

        def __init__(self, payload: object, headers: dict[str, str] | None = None) -> None:
            self._data = json.dumps(payload).encode("utf-8")
            self.headers = headers or {}

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_urlopen_large(req, **_kw):
        nonlocal calls
        calls += 1
        url = req.full_url
        if url.endswith("/repos/org/giant"):
            return FakeResp({"size": 150_000})  # ~146 MB > 100 MB
        if url.endswith("/languages"):
            return FakeResp({"Python": 50_000})
        if "/commits?per_page=1" in url and "&page=" not in url:
            return FakeResp(
                [{"commit": {"author": {"date": "2026-12-01T00:00:00Z"}}}],
                headers={"Link": '<https://api.github.com/repos/org/giant/commits?per_page=1&page=120>; rel="last"'},
            )
        return FakeResp([{"commit": {"author": {"date": "2022-01-01T00:00:00Z"}}}])

    monkeypatch.setattr(services.urllib.request, "urlopen", fake_urlopen_large)
    r1 = public_client.post("/analyze", json={"repo_url": "https://github.com/org/giant"})
    assert r1.status_code == 422
    assert r1.json()["code"] == "too_large"
    assert "100 MB" in r1.json()["message"]
    calls_first = calls

    # Second check within 24 hours hits negative cache cleanly without extra API calls.
    r2 = public_client.post("/analyze", json={"repo_url": "https://github.com/org/giant"})
    assert r2.status_code == 422
    assert calls == calls_first

    # Advance fake clock past 24 hours -> negative cache expires.
    public_client.fake_clock[0] += 86401.0  # type: ignore[attr-defined]
    r3 = public_client.post("/analyze", json={"repo_url": "https://github.com/org/giant"})
    assert r3.status_code == 422
    assert calls > calls_first

    # Rate limit / network failure returns 503 and starts NO job.
    def fake_urlopen_fail(*_a, **_kw):
        raise urllib.error.URLError("rate limit")

    monkeypatch.setattr(services.urllib.request, "urlopen", fake_urlopen_fail)
    r_err = public_client.post("/analyze", json={"repo_url": "https://github.com/org/transient"})
    assert r_err.status_code == 503
    assert "Couldn't check this repository right now" in r_err.json()["detail"]


def test_result_cache_ttl_returns_existing_job_without_reanalysis(
    public_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Within GITRISK_RESULT_TTL_HOURS, repeated or forced POST /analyze returns the cached job_id."""
    monkeypatch.setenv("GITRISK_RESULT_TTL_HOURS", "24")
    monkeypatch.setattr(
        services,
        "check_repo_eligibility",
        lambda *_a, **_kw: {"tier": "model", "codes": ["eligible"], "messages": [], "stats": {}},
    )
    monkeypatch.setattr(services, "run_analysis", lambda _job_id: None)

    with session_scope() as db:
        repo = Repo(url="https://github.com/psf/requests", owner="psf", name="requests")
        db.add(repo)
        db.commit()
        db.refresh(repo)
        cached_job = Job(
            id="cached-job-1",
            repo_id=repo.id,
            status="done",
            stage="done",
            finished_at=datetime.now(timezone.utc) - timedelta(hours=2),
        )
        db.add(cached_job)
        db.commit()

    resp = public_client.post(
        "/analyze",
        json={"repo_url": "https://github.com/PSF/Requests/", "force": True},
    )
    assert resp.status_code == 202
    assert resp.json()["job_id"] == "cached-job-1"


def test_empty_data_startup_purge_max_disk_and_restart_orphan_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing data/ starts cleanly; stale clones purge on startup; data cap triggers 503; restart jobs return 404."""
    missing_data = tmp_path / "fresh_data"
    assert not missing_data.exists()

    monkeypatch.setenv("GITRISK_PUBLIC_MODE", "1")
    monkeypatch.setenv("GITRISK_MAX_DATA_GB", "0.01")
    monkeypatch.setattr(services, "REPOS_DIR", missing_data / "repos")
    monkeypatch.setattr(services, "CACHE_DIR", missing_data / "features" / "cache")
    monkeypatch.setattr(services, "FEATURES_DIR", missing_data / "features")
    monkeypatch.setattr(services, "MODELS_DIR", missing_data / "models")
    monkeypatch.setattr(services, "REPORTS_DIR", missing_data / "reports")

    # Pre-seed old (>7h) and fresh (<1h) clone folders.
    old_clone = missing_data / "repos" / "old__repo"
    new_clone = missing_data / "repos" / "new__repo"
    old_clone.mkdir(parents=True)
    new_clone.mkdir(parents=True)
    now = time.time()
    os.utime(old_clone, (now - 7 * 3600, now - 7 * 3600))
    os.utime(new_clone, (now - 600, now - 600))

    db_url = f"sqlite:///{missing_data / 'gitrisk.db'}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    configure_database(db_url)

    # Insert an orphan running job from an earlier server instance.
    with session_scope() as db:
        r = Repo(url="https://github.com/org/stale", owner="org", name="stale")
        db.add(r)
        db.commit()
        db.refresh(r)
        db.add(
            Job(
                id="orphan-running-job",
                repo_id=r.id,
                status="running",
                stage="cloning",
                server_instance_id="previous-instance-uuid",
            )
        )
        db.commit()

    app = api_main.create_app()
    api_main.rate_limiter.reset()
    with TestClient(app) as client:
        assert not old_clone.exists()
        assert new_clone.exists()

        # Orphan running job from earlier instance must not be reported as running -> 404.
        assert client.get("/jobs/orphan-running-job").status_code == 404

        # Exceed disk cap (~10.5 MB > 0.01 GB) -> 503 with Retry-After.
        (missing_data / "big.bin").write_bytes(b"a" * (12 * 1024 * 1024))
        full_resp = client.post("/analyze", json={"repo_url": "https://github.com/org/any"})
        assert full_resp.status_code == 503
        assert "Retry-After" in full_resp.headers


def test_health_is_fast_while_worker_busy(
    public_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health answers under 1 second without touching DB/git even while a job is running."""
    monkeypatch.setenv("GITRISK_MAX_CONCURRENT_JOBS", "1")
    in_job = threading.Event()
    release_job = threading.Event()

    with session_scope() as db:
        repo = Repo(url="https://github.com/org/busy", owner="org", name="busy")
        db.add(repo)
        db.commit()
        db.refresh(repo)
        db.add(
            Job(
                id="busy-job",
                repo_id=repo.id,
                status="queued",
                stage="queued",
                server_instance_id=api_main.CURRENT_INSTANCE_ID,
            )
        )
        db.commit()

    def slow_clone(*_a, **_kw):
        in_job.set()
        release_job.wait(timeout=5.0)
        raise services.JobCancelledError("done")

    monkeypatch.setattr(services, "_clone_or_fetch_repo", slow_clone)
    worker = threading.Thread(target=services.run_analysis, args=("busy-job",), daemon=True)
    worker.start()
    try:
        assert in_job.wait(timeout=5.0)
        t0 = time.monotonic()
        resp = public_client.get("/health")
        elapsed = time.monotonic() - t0
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}
        assert elapsed < 1.0
    finally:
        release_job.set()
        worker.join(timeout=5.0)


def test_public_mode_cors_docs_hidden_and_port_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public mode honors GITRISK_CORS_ORIGINS (no credentials+*), hides docs, and parses PORT."""
    monkeypatch.setenv("GITRISK_PUBLIC_MODE", "1")
    monkeypatch.setenv("GITRISK_CORS_ORIGINS", "https://gitrisk.vercel.app,https://demo.example.com")
    configure_database(f"sqlite:///{tmp_path / 'cors.db'}")
    api_main.rate_limiter.reset()

    app = api_main.create_app()
    with TestClient(app) as client:
        allowed = client.get("/health", headers={"Origin": "https://gitrisk.vercel.app"})
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "https://gitrisk.vercel.app"
        assert allowed.headers.get("access-control-allow-credentials") != "true"

        disallowed = client.get("/health", headers={"Origin": "https://evil.example.com"})
        assert disallowed.status_code == 200
        assert "access-control-allow-origin" not in disallowed.headers

        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

    monkeypatch.delenv("PORT", raising=False)
    assert resolve_port() == 8000
    monkeypatch.setenv("PORT", "10000")
    assert resolve_port() == 10000
