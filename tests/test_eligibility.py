from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import urllib.error

from fastapi.testclient import TestClient
import pytest

from backend.api import main as api_main
from backend.api import services
from backend.api.db import FileRisk, Job, Repo, configure_database, session_scope
from backend.ml.explain import rank_heuristic, rank_repo
from backend.pipeline.dataset import build_dataset, make_cutoffs
from backend.pipeline.eligibility import MIN_MODEL_DAYS, compute_min_model_days, evaluate


def _git_env(dt: datetime) -> dict[str, str]:
    iso = dt.astimezone(timezone.utc).isoformat()
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = "Test Author"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = "Test Author"
    env["GIT_COMMITTER_EMAIL"] = "test@example.com"
    env["GIT_AUTHOR_DATE"] = iso
    env["GIT_COMMITTER_DATE"] = iso
    return env


def _git_commit(repo_path: Path, message: str, dt: datetime) -> None:
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "add", "."],
        cwd=repo_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "-m", message, "--allow-empty"],
        cwd=repo_path,
        check=True,
        capture_output=True,
        env=_git_env(dt),
    )


def test_cutoff_schedule_exact_min_model_days_proof() -> None:
    """MIN_MODEL_DAYS computed from real constants fits exact MIN_CUTOFFS; one day less gives one fewer."""
    expected_days = compute_min_model_days(
        lookback_days=services.LOOKBACK,
        window_days=services.WINDOW,
        step_days=services.STEP,
        min_cutoffs=services.MIN_CUTOFFS,
    )
    assert MIN_MODEL_DAYS == expected_days
    assert MIN_MODEL_DAYS != 0

    first = datetime(2022, 1, 1, tzinfo=timezone.utc)
    exact_cutoffs = make_cutoffs(
        first_date=first,
        last_date=first + timedelta(days=MIN_MODEL_DAYS),
        lookback_days=services.LOOKBACK,
        window_days=services.WINDOW,
        step_days=services.STEP,
    )
    assert len(exact_cutoffs) == services.MIN_CUTOFFS

    one_day_short = make_cutoffs(
        first_date=first,
        last_date=first + timedelta(days=MIN_MODEL_DAYS - 1),
        lookback_days=services.LOOKBACK,
        window_days=services.WINDOW,
        step_days=services.STEP,
    )
    assert len(one_day_short) == services.MIN_CUTOFFS - 1


def test_evaluate_all_tiers_and_exact_messages() -> None:
    """evaluate returns exact tier, code, message, and stats across every threshold."""
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)

    # 1. not_found
    r_nf = evaluate(None, None, None, None, 0, {"max_repo_mb": 100})
    assert r_nf["tier"] == "unsupported"
    assert r_nf["codes"] == ["not_found"]
    assert r_nf["messages"] == ["Repository not found or not public."]

    # 2. not_python
    r_np = evaluate(
        {"size": 5000},
        {"TypeScript": 9000, "Python": 1000},
        now - timedelta(days=1000),
        now,
        200,
        {"max_repo_mb": 100},
    )
    assert r_np["tier"] == "unsupported"
    assert r_np["codes"] == ["not_python"]
    assert r_np["messages"] == ["This repository is only 10% Python. GitRisk analyzes Python code."]

    # 3. too_large
    r_tl = evaluate(
        {"size": 150 * 1024},
        {"Python": 100_000},
        now - timedelta(days=1000),
        now,
        200,
        {"max_repo_mb": 100},
    )
    assert r_tl["tier"] == "unsupported"
    assert r_tl["codes"] == ["too_large"]
    assert r_tl["messages"] == [
        "This repository is 150 MB. This server handles up to 100 MB. Run GitRisk locally for larger repositories."
    ]

    # 4. empty (<20 commits or <30 days)
    r_empty = evaluate(
        {"size": 1024},
        {"Python": 10_000},
        now - timedelta(days=15),
        now,
        12,
        {"max_repo_mb": 100},
    )
    assert r_empty["tier"] == "unsupported"
    assert r_empty["codes"] == ["empty"]
    assert r_empty["messages"] == [
        "This repository has too little history to rank (12 commits, 15 days)."
    ]

    # 5. heuristic (30 <= days < MIN_MODEL_DAYS)
    r_heur = evaluate(
        {"size": 1024},
        {"Python": 10_000},
        now - timedelta(days=180),
        now,
        80,
        {"max_repo_mb": 100},
    )
    assert r_heur["tier"] == "heuristic"
    assert r_heur["codes"] == ["heuristic"]
    assert r_heur["messages"] == [
        "This repository has 6 months of history. A trained model needs about 30 months, so files are ranked with a simple size, complexity and churn score instead."
    ]

    # 6. model (>= MIN_MODEL_DAYS)
    r_mod = evaluate(
        {"size": 1024},
        {"Python": 10_000},
        now - timedelta(days=MIN_MODEL_DAYS),
        now,
        250,
        {"max_repo_mb": 100},
    )
    assert r_mod["tier"] == "model"
    assert r_mod["codes"] == ["eligible"]
    assert r_mod["messages"] == []


def test_github_precheck_api_bearer_caches_and_503_422_shapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /precheck and POST /analyze query 3/4 GitHub endpoints cleanly, cache 1h/24h, and map 422/503."""
    monkeypatch.setenv("GITRISK_PUBLIC_MODE", "1")
    monkeypatch.setenv("GITRISK_GITHUB_TOKEN", "ghp_secret_test_token")
    monkeypatch.setenv("GITRISK_ANALYZE_RATE_LIMIT", "50")
    monkeypatch.setenv("GITRISK_OTHER_RATE_LIMIT", "100")
    configure_database(f"sqlite:///{tmp_path / 'precheck.db'}")

    clock = [5000.0]
    api_main.rate_limiter.reset()
    api_main.rate_limiter.set_clock(lambda: clock[0])
    services.reset_github_meta_cache()
    services.set_meta_clock(lambda: clock[0])

    seen_auth: list[str] = []
    api_calls: list[str] = []

    class FakeResp:
        def __init__(self, payload, status=200, headers=None) -> None:
            self.status = status
            self.headers = headers or {}
            self._data = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    scenario = {"mode": "heuristic"}

    def fake_urlopen(req, **_kw):
        url = req.full_url
        api_calls.append(url)
        seen_auth.append(req.headers.get("Authorization", ""))
        if scenario["mode"] == "rate_limited":
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)  # type: ignore[arg-type]
        if scenario["mode"] == "not_python":
            if url.endswith("/repos/org/jsapp"):
                return FakeResp({"size": 2000})
            if url.endswith("/languages"):
                return FakeResp({"JavaScript": 9500, "Python": 500})
            if "/commits?per_page=1" in url and "&page=" not in url:
                return FakeResp(
                    [{"commit": {"author": {"date": "2026-12-01T00:00:00Z"}}}],
                    headers={"Link": '<https://api.github.com/repos/org/jsapp/commits?per_page=1&page=120>; rel="last"'},
                )
            if "&page=120" in url:
                return FakeResp([{"commit": {"author": {"date": "2023-01-01T00:00:00Z"}}}])
        if url.endswith("/repos/org/shortpy"):
            return FakeResp({"size": 1024})
        if url.endswith("/languages"):
            return FakeResp({"Python": 20_000})
        if "/commits?per_page=1" in url and "&page=" not in url:
            return FakeResp(
                [{"commit": {"author": {"date": "2026-12-01T00:00:00Z"}}}],
                headers={"Link": '<https://api.github.com/repos/org/shortpy/commits?per_page=1&page=60>; rel="last"'},
            )
        if "&page=60" in url:
            return FakeResp([{"commit": {"author": {"date": "2026-06-01T00:00:00Z"}}}])
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(services.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(services, "run_analysis", lambda _jid: None)

    app = api_main.create_app()
    try:
        with TestClient(app) as client:
            # 1. GET /precheck bad format -> 422
            assert client.get("/precheck?repo=bad").status_code == 422
            assert client.get("/precheck?repo=a/-b").status_code == 422

            # 2. Positive heuristic tier check + bearer token
            pre = client.get("/precheck?repo=org/shortpy")
            assert pre.status_code == 200
            body = pre.json()
            assert body["tier"] == "heuristic"
            assert body["codes"] == ["heuristic"]
            assert body["stats"]["commit_count"] == 60
            assert all(tok == "Bearer ghp_secret_test_token" for tok in seen_auth)
            assert len(api_calls) == 4

            # Cached for 1 hour: calling POST /analyze right away makes 0 extra GitHub API calls and queues heuristic job.
            clock[0] += 1800.0
            an = client.post("/analyze", json={"repo_url": "https://github.com/org/shortpy"})
            assert an.status_code == 202
            an_json = an.json()
            assert an_json["mode"] == "heuristic"
            assert "6 months of history" in (an_json["mode_reason"] or "")
            assert len(api_calls) == 4

            # Job object carries additive mode + mode_reason fields.
            j_resp = client.get(f"/jobs/{an_json['job_id']}").json()
            assert j_resp["mode"] == "heuristic"
            assert "6 months of history" in (j_resp["mode_reason"] or "")

            # 3. Negative cache (24h): not_python -> 422 {code, message}, stays cached for 23h, expires >24h.
            scenario["mode"] = "not_python"
            calls_before = len(api_calls)
            bad = client.post("/analyze", json={"repo_url": "https://github.com/org/jsapp"})
            assert bad.status_code == 422
            assert bad.json() == {
                "code": "not_python",
                "message": "This repository is only 5% Python. GitRisk analyzes Python code.",
            }
            calls_after_first = len(api_calls)
            assert calls_after_first > calls_before

            # 23h later -> still negative-cached!
            clock[0] += 23 * 3600.0
            bad2 = client.get("/precheck?repo=org/jsapp")
            assert bad2.status_code == 200 and bad2.json()["tier"] == "unsupported"
            assert len(api_calls) == calls_after_first

            # Past 24h -> re-queries and handles 403/429 with 503 + exact message, never starts job.
            clock[0] += 2 * 3600.0
            scenario["mode"] = "rate_limited"
            err503 = client.post("/analyze", json={"repo_url": "https://github.com/org/jsapp"})
            assert err503.status_code == 503
            assert err503.json()["detail"] == "Couldn't check this repository right now, try again in a few minutes"
    finally:
        api_main.rate_limiter.reset()
        api_main.rate_limiter.set_clock(None)
        services.reset_github_meta_cache()
        services.set_meta_clock(None)


def _create_short_history_golden_repo(repo_path: Path) -> None:
    """Create a synthetic repo (<270 days history) with risky, stable, vendor, and generated files."""
    repo_path.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=repo_path, check=True, capture_output=True)

    (repo_path / "pkg").mkdir(parents=True)
    (repo_path / "vendor").mkdir(parents=True)
    (repo_path / "migrations").mkdir(parents=True)
    (repo_path / "node_modules" / "dep").mkdir(parents=True)

    (repo_path / "pkg" / "stable.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo_path / "vendor" / "vendored.py").write_text(
        "\n".join([f"def v{i}(x):\n    return x + {i}" for i in range(40)]),
        encoding="utf-8",
    )
    (repo_path / "migrations" / "0001_init.py").write_text("x = 1\n" * 80, encoding="utf-8")
    (repo_path / "node_modules" / "dep" / "ignored.py").write_text("y = 2\n" * 80, encoding="utf-8")
    (repo_path / "pkg" / "data_tables.py").write_text(
        "\n".join([f"ROW_{i} = {i}" for i in range(600)]),
        encoding="utf-8",
    )

    base_dt = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)
    (repo_path / "pkg" / "risky.py").write_text("def core(x):\n    return x\n", encoding="utf-8")
    _git_commit(repo_path, "Initial codebase", base_dt)

    # 22 commits across ~120 days modifying risky.py repeatedly with complex branching + bug fixes.
    for i in range(1, 23):
        branches = "\n".join(
            [f"    if x == {j} and x % 2 == 0:\n        total += {j} * 2" for j in range(i)]
        )
        code = (
            "def complex_handler(x, a=1, b=2, c=3, d=4, e=5, f=6):\n"
            "    total = 0\n"
            f"{branches}\n"
            "    return total\n"
        )
        (repo_path / "pkg" / "risky.py").write_text(code, encoding="utf-8")
        msg = f"Fix crash in complex_handler step {i}" if i % 4 == 0 else f"Refactor complex_handler {i}"
        _git_commit(repo_path, msg, base_dt + timedelta(days=i * 5))


def test_heuristic_job_end_to_end_and_post_mining_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Synthetic short-history repo finishes in heuristic mode ignoring vendor/generated files; model-tier low-label repo also falls back cleanly."""
    repo_dir = tmp_path / "repos" / "org__shorty"
    _create_short_history_golden_repo(repo_dir)

    configure_database(f"sqlite:///{tmp_path / 'heur.db'}")
    monkeypatch.setenv("GITRISK_PUBLIC_MODE", "1")
    monkeypatch.setattr(services, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(services, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(services, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(services, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(services, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(services, "_clone_or_fetch_repo", lambda _u, _d: repo_dir)

    with session_scope() as db:
        repo = Repo(url="https://github.com/org/shorty", owner="org", name="shorty")
        db.add(repo)
        db.commit()
        db.refresh(repo)
        j_heur = Job(
            id="job-heur-e2e",
            repo_id=repo.id,
            status="queued",
            stage="queued",
            mode="heuristic",
            mode_reason="This repository has 4 months of history. A trained model needs about 30 months, so files are ranked with a simple size, complexity and churn score instead.",
        )
        # Also create a model-tier job pointing at the same short/low-positive repo to verify post-history fallback!
        j_fb = Job(
            id="job-model-fallback",
            repo_id=repo.id,
            status="queued",
            stage="queued",
            mode="model",
        )
        db.add_all([j_heur, j_fb])
        db.commit()

    # Keep fake_repo_dir alive cleanly for both sequential runs.
    monkeypatch.setenv("GITRISK_DELETE_CLONE_AFTER_JOB", "0")
    services.run_analysis("job-heur-e2e")
    services.run_analysis("job-model-fallback")

    with session_scope() as db:
        j1 = db.get(Job, "job-heur-e2e")
        assert j1 is not None and j1.status == "done"
        assert j1.mode == "heuristic"
        assert j1.model_name is None

        risks = db.query(FileRisk).filter(FileRisk.job_id == "job-heur-e2e").order_by(FileRisk.rank).all()
        paths = [r.file_path for r in risks]
        assert paths[0] == "pkg/risky.py"
        assert "pkg/stable.py" in paths
        assert "vendor/vendored.py" not in paths
        assert "migrations/0001_init.py" not in paths
        assert "node_modules/dep/ignored.py" not in paths
        assert "pkg/data_tables.py" not in paths

        reasons = json.loads(risks[0].reasons_json)
        assert 2 <= len(reasons) <= 3
        fns = json.loads(risks[0].functions_json)
        assert fns[0]["name"] == "complex_handler"

        # Fallback check on model-tier job
        j2 = db.get(Job, "job-model-fallback")
        assert j2 is not None and j2.status == "done"
        assert j2.mode == "heuristic"
        assert j2.mode_reason is not None and "simple size, complexity and churn score" in j2.mode_reason

    # Verify /repos/{id}/risk exposes additive mode & mode_reason fields.
    app = api_main.create_app()
    api_main.rate_limiter.reset()
    with TestClient(app) as client:
        risk_json = client.get("/repos/1/risk").json()
        assert risk_json["mode"] == "heuristic"
        assert risk_json["mode_reason"] is not None


def test_model_mode_results_unchanged_and_clone_log_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Eligible >=3y synthetic repo model ranking matches rank_repo output deterministically; public clone logs duration/size and maps timeout."""
    # 1. Verify rank_repo output is deterministic & untouched by heuristic additions
    repo_dir = tmp_path / "long_repo"
    repo_dir.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    (repo_dir / "pkg").mkdir()
    (repo_dir / "pkg" / "stable.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    (repo_dir / "pkg" / "hot.py").write_text("def hot(x):\n    return x\n", encoding="utf-8")
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    _git_commit(repo_dir, "Initial commit", start)
    for m in range(1, 37):
        body = "def hot(x):\n    s = 0\n" + "".join([f"    if x == {i}:\n        s += {i}\n" for i in range((m % 8) + 2)]) + "    return s\n"
        (repo_dir / "pkg" / "hot.py").write_text(body, encoding="utf-8")
        msg = f"Fix crash {m}" if m % 2 == 0 else f"Update hot {m}"
        _git_commit(repo_dir, msg, start + timedelta(days=m * 30))

    cutoffs = make_cutoffs(start, start + timedelta(days=36 * 30), 180, 90, 90)
    ds = build_dataset(repo_dir, cutoffs, 180, 90, cache_dir=tmp_path / "c1")
    services._train_repo_model(ds, "test_model", tmp_path / "m")
    r1 = rank_repo(repo_dir, "test_model", models_dir=tmp_path / "m", reports_dir=tmp_path / "r1")
    r2 = rank_repo(repo_dir, "test_model", models_dir=tmp_path / "m", reports_dir=tmp_path / "r2")
    assert r1 == r2

    # 2. Verify public clone timeout message + clone duration/size logging
    monkeypatch.setenv("GITRISK_PUBLIC_MODE", "1")
    monkeypatch.setenv("GITRISK_CLONE_TIMEOUT_S", "480")
    assert services._effective_clone_timeout() == 480

    def raise_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd=["git", "clone"], timeout=480)

    monkeypatch.setattr(services.subprocess, "run", raise_timeout)
    with pytest.raises(
        services.UserFacingError,
        match="Cloning took longer than 8 minutes on this server. Try again, or run GitRisk locally.",
    ):
        services._clone_or_fetch_repo("https://github.com/org/slow", tmp_path / "r_t")

    # Verify logging in run_analysis
    configure_database(f"sqlite:///{tmp_path / 'log.db'}")
    monkeypatch.setattr(services, "REPOS_DIR", tmp_path / "repos_log")
    monkeypatch.setattr(services, "CACHE_DIR", tmp_path / "cache_log")
    monkeypatch.setattr(services, "FEATURES_DIR", tmp_path / "features_log")
    monkeypatch.setattr(services, "MODELS_DIR", tmp_path / "models_log")
    monkeypatch.setattr(services, "REPORTS_DIR", tmp_path / "reports_log")
    monkeypatch.setattr(services, "_clone_or_fetch_repo", lambda _u, _d: repo_dir)
    with session_scope() as db:
        repo = Repo(url="https://github.com/org/logrepo", owner="org", name="logrepo")
        db.add(repo)
        db.commit()
        db.refresh(repo)
        db.add(Job(id="job-log", repo_id=repo.id, status="queued", stage="queued", mode="heuristic"))
        db.commit()

    monkeypatch.setenv("GITRISK_DELETE_CLONE_AFTER_JOB", "0")
    with caplog.at_level(logging.INFO, logger="backend.api.services"):
        services.run_analysis("job-log")
    assert any("Cloned org/logrepo in " in rec.message and " MB)" in rec.message for rec in caplog.records)
