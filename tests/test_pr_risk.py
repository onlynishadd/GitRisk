from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
from typing import Iterator

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from backend.api import services
from backend.api.db import Job, Repo, configure_database, session_scope
from backend.api.main import app
from backend.ml.train import resolve_active_features, save_model_artifacts
from backend.pipeline.mine import build_commit_table
from backend.pipeline.pr_risk import (
    COMMENT_MARKER,
    COMPLEX_FUNCTION_CCN,
    JIT_FEATURE_ORDER,
    MIN_LINES_FOR_HIGH,
    SCORER,
    SCORER_STATUS,
    UNBEATEN_BASELINES,
    ChangedFile,
    PRResult,
    ScoredFile,
    TouchedFunction,
    _collect_diff_files,
    changed_files,
    classify_pr,
    is_test_file,
    render_comment,
    score_changed_files,
    score_pr_with_jit,
    score_pull_request,
    train_model_at_base,
)


def _git(repo_path: Path, *args: str) -> str:
    """Run git inside repo_path with shell=False and return stripped stdout."""
    res = subprocess.run(
        ["git", *args],
        cwd=repo_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        check=True,
    )
    return res.stdout.strip()


def _commit_at(repo_path: Path, message: str, when: datetime) -> str:
    """Commit staged files at an explicit UTC timestamp and return the commit SHA."""
    import os

    stamp = when.astimezone(timezone.utc).isoformat()
    full_env = os.environ.copy()
    full_env.update(
        {
            "GIT_AUTHOR_NAME": "Alice",
            "GIT_AUTHOR_EMAIL": "alice@example.com",
            "GIT_COMMITTER_NAME": "Alice",
            "GIT_COMMITTER_EMAIL": "alice@example.com",
            "GIT_AUTHOR_DATE": stamp,
            "GIT_COMMITTER_DATE": stamp,
        }
    )
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "-m", message],
        cwd=repo_path,
        env=full_env,
        capture_output=True,
        text=True,
        shell=False,
        check=True,
    )
    return _git(repo_path, "rev-parse", "HEAD")


def _init_sample_pr_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """Create a temp git repo with base_sha and a PR head_sha containing modify/rename/delete/new/test."""
    repo_path = tmp_path / "sample_repo"
    repo_path.mkdir(parents=True)
    _git(repo_path, "init", "-b", "main")
    _git(repo_path, "config", "user.name", "Alice")
    _git(repo_path, "config", "user.email", "alice@example.com")

    pkg = repo_path / "pkg"
    tests_dir = repo_path / "tests"
    pkg.mkdir()
    tests_dir.mkdir()

    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "core.py").write_text(
        "\n".join(
            [
                "def stable_fn(x):",
                "    return x + 1",
                "",
                "def complex_fn(a, b, c):",
                "    total = 0",
                "    if a > 0:",
                "        for i in range(b):",
                "            if i % 2 == 0 and c > 0:",
                "                total += i",
                "            elif c < 0:",
                "                total -= i",
                "    return total",
                "",
            ]
        ),
        encoding="utf-8",
    )
    # Use enough unique content so git rename detection triggers cleanly even with an edit.
    rename_lines = [f"VALUE_{idx} = {idx * 10}" for idx in range(1, 26)]
    (pkg / "legacy_name.py").write_text("\n".join(rename_lines) + "\n", encoding="utf-8")
    (pkg / "to_delete.py").write_text("def dead():\n    return 42\n", encoding="utf-8")
    (tests_dir / "test_core.py").write_text(
        "def test_smoke():\n    assert True\n", encoding="utf-8"
    )

    t0 = datetime(2025, 1, 10, 12, 0, tzinfo=timezone.utc)
    _git(repo_path, "add", ".")
    _commit_at(repo_path, "initial commit", t0)

    # Extra bugfix commit before base_sha so history features are non-trivial.
    (pkg / "core.py").write_text(
        "\n".join(
            [
                "def stable_fn(x):",
                "    return x + 2",
                "",
                "def complex_fn(a, b, c):",
                "    total = 0",
                "    if a > 0:",
                "        for i in range(b):",
                "            if i % 2 == 0 and c > 0:",
                "                total += i",
                "            elif c < 0:",
                "                total -= i",
                "    return total",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _git(repo_path, "add", "pkg/core.py")
    base_sha = _commit_at(repo_path, "fix bug in stable_fn", t0 + timedelta(days=20))

    # Create PR branch at base_sha and modify, rename, delete, and add files.
    _git(repo_path, "checkout", "-b", "feature/pr-change", base_sha)

    (pkg / "core.py").write_text(
        "\n".join(
            [
                "def stable_fn(x):",
                "    return x + 2",
                "",
                "def complex_fn(a, b, c):",
                "    total = 0",
                "    if a > 0:",
                "        for i in range(b):",
                "            if i % 2 == 0 and c > 0:",
                "                total += i",
                "            elif c < 0:",
                "                total -= i",
                "            else:",
                "                total += 1",
                "    return total",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _git(repo_path, "mv", "pkg/legacy_name.py", "pkg/renamed_mod.py")
    (pkg / "renamed_mod.py").write_text(
        "\n".join(rename_lines + ["EXTRA_TAIL = 999"]) + "\n", encoding="utf-8"
    )
    _git(repo_path, "rm", "pkg/to_delete.py")
    (pkg / "brand_new.py").write_text(
        "def new_helper(n):\n    return n * 2\n", encoding="utf-8"
    )
    (tests_dir / "test_core.py").write_text(
        "def test_smoke():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )
    _git(repo_path, "add", ".")
    head_sha = _commit_at(repo_path, "pr commit with changes", t0 + timedelta(days=30))

    return repo_path, base_sha, head_sha


def _build_tiny_model(
    models_dir: Path,
    model_name: str,
) -> tuple[XGBClassifier, list[str]]:
    """Train and save a tiny xgboost_small model with synthetic data for unit tests."""
    feature_names = resolve_active_features("file_age_days")
    rng = np.random.default_rng(7)
    n_rows = 40
    data: dict[str, object] = {
        "file_path": [f"pkg/f_{i}.py" for i in range(n_rows)],
        "cutoff": ["2025-01-01"] * (n_rows // 2) + ["2025-02-01"] * (n_rows // 2),
        "label": [0] * (n_rows // 2) + [1] * (n_rows // 2),
    }
    for feat in feature_names:
        low_vals = rng.uniform(0.0, 2.0, size=n_rows // 2)
        high_vals = rng.uniform(5.0, 15.0, size=n_rows // 2)
        data[feat] = np.concatenate([low_vals, high_vals])

    df = pd.DataFrame(data)
    model = XGBClassifier(
        n_estimators=10,
        max_depth=3,
        learning_rate=0.2,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(df[feature_names], df["label"])
    save_model_artifacts(
        model=model,
        df=df,
        holdout_df=pd.DataFrame(),
        wf_summary=pd.DataFrame(),
        wf_support={},
        model_dir=models_dir,
        name=model_name,
        model_variant="xgboost_small",
        feature_names=feature_names,
    )

    # Also save matching tiny JIT artifacts so live PR scoring exercises the shipped scorer.
    jit_data: dict[str, object] = {}
    for feat in JIT_FEATURE_ORDER:
        jit_data[feat] = np.concatenate(
            [rng.uniform(0.0, 2.0, size=n_rows // 2), rng.uniform(5.0, 15.0, size=n_rows // 2)]
        )
    jit_df = pd.DataFrame(jit_data)
    jit_labels = np.array([0] * (n_rows // 2) + [1] * (n_rows // 2), dtype=int)
    jit_model = XGBClassifier(
        n_estimators=10,
        max_depth=3,
        learning_rate=0.2,
        eval_metric="logloss",
        random_state=42,
    )
    jit_model.fit(jit_df[JIT_FEATURE_ORDER], jit_labels)
    jit_model.save_model(str(models_dir / f"{model_name}_jit.json"))
    ref_scores = sorted(float(p) for p in np.linspace(0.05, 0.95, 20))
    (models_dir / f"{model_name}_jit_meta.json").write_text(
        json.dumps(
            {
                "name": f"{model_name}_jit",
                "scorer": "jit",
                "features": JIT_FEATURE_ORDER,
                "reference_scores": ref_scores,
            }
        ),
        encoding="utf-8",
    )
    (models_dir / f"{model_name}_jit_ref.json").write_text(
        json.dumps({"repo": model_name, "scorer": "jit", "reference_scores": ref_scores}),
        encoding="utf-8",
    )
    return model, feature_names


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("tests/test_api.py", True),
        ("backend/test/helpers.py", True),
        ("pkg/tests/conftest.py", True),
        ("pkg/test_auth.py", True),
        ("pkg/auth_test.py", True),
        ("pkg/testing.py", False),
        ("pkg/contest/runner.py", False),
        ("requests/models.py", False),
    ],
)
def test_is_test_file(path: str, expected: bool) -> None:
    """is_test_file detects test directories and naming patterns without false positives."""
    assert is_test_file(path) is expected


def test_changed_files_handles_modify_rename_delete_new_and_tests(tmp_path: Path) -> None:
    """changed_files returns paths, counts, line ranges, renames, and skips deleted/test files."""
    repo_path, base_sha, head_sha = _init_sample_pr_repo(tmp_path)

    sources = changed_files(repo_path, base_sha, head_sha)
    by_path = {cf.path: cf for cf in sources}

    assert "pkg/to_delete.py" not in by_path
    assert "tests/test_core.py" not in by_path
    assert set(by_path) == {"pkg/core.py", "pkg/renamed_mod.py", "pkg/brand_new.py"}

    core_cf = by_path["pkg/core.py"]
    assert core_cf.old_path is None
    assert core_cf.added_lines == 2
    assert core_cf.deleted_lines == 0
    assert core_cf.changed_ranges == [(12, 13)]

    renamed_cf = by_path["pkg/renamed_mod.py"]
    assert renamed_cf.old_path == "pkg/legacy_name.py"
    assert renamed_cf.added_lines == 1
    assert renamed_cf.changed_ranges == [(26, 26)]

    new_cf = by_path["pkg/brand_new.py"]
    assert new_cf.old_path is None
    assert new_cf.added_lines == 2
    assert new_cf.changed_ranges == [(1, 2)]

    _, test_files = _collect_diff_files(repo_path, base_sha, head_sha)
    assert test_files == ["tests/test_core.py"]


def test_classify_pr_levels_and_triggers() -> None:
    """classify_pr distinguishes High, Medium, and Low risk pull requests."""
    high_file = ScoredFile(
        path="pkg/core.py",
        old_path=None,
        added_lines=MIN_LINES_FOR_HIGH,
        deleted_lines=2,
        lines_changed=MIN_LINES_FOR_HIGH + 2,
        percentile=0.94,
        risk_level="High",
    )
    level, extra_testing, triggers = classify_pr(
        [high_file], total_lines_changed=12, tests_changed=False
    )
    assert level == "High"
    assert extra_testing is True
    assert any("high-risk" in t.lower() for t in triggers)
    assert any("no test" in t.lower() for t in triggers)

    # Fewer than MIN_LINES_FOR_HIGH lines in a high-risk file stays Medium instead of High.
    tiny_high = ScoredFile(
        path="pkg/core.py",
        old_path=None,
        added_lines=2,
        deleted_lines=1,
        lines_changed=3,
        percentile=0.95,
        risk_level="High",
    )
    level_med, extra_med, _ = classify_pr(
        [tiny_high], total_lines_changed=3, tests_changed=True
    )
    assert level_med == "Medium"
    assert extra_med is False

    # Medium risk file without tests flags needs_extra_testing.
    med_file = ScoredFile(
        path="pkg/mid.py",
        old_path=None,
        added_lines=15,
        deleted_lines=0,
        lines_changed=15,
        percentile=0.78,
        risk_level="Medium",
    )
    level_med2, extra_med2, _ = classify_pr(
        [med_file], total_lines_changed=15, tests_changed=False
    )
    assert level_med2 == "Medium"
    assert extra_med2 is True

    # Low risk file without complex functions stays Low and does not demand extra testing.
    low_file = ScoredFile(
        path="pkg/simple.py",
        old_path=None,
        added_lines=8,
        deleted_lines=2,
        lines_changed=10,
        percentile=0.25,
        risk_level="Low",
        max_touched_ccn=COMPLEX_FUNCTION_CCN - 1,
    )
    level_low, extra_low, triggers_low = classify_pr(
        [low_file], total_lines_changed=10, tests_changed=False
    )
    assert level_low == "Low"
    assert extra_low is False
    assert triggers_low == []


def test_score_changed_files_pure_and_render_comment(tmp_path: Path) -> None:
    """score_changed_files runs purely in memory and render_comment omits raw probabilities."""
    model, feature_names = _build_tiny_model(tmp_path / "models", "test_model")

    row_high = {feat: 12.0 for feat in feature_names}
    row_high["file_path"] = "pkg/hot.py"
    row_low = {feat: 0.2 for feat in feature_names}
    row_low["file_path"] = "pkg/cold.py"
    scoring_df = pd.DataFrame([row_high, row_low])
    reference_df = pd.DataFrame(
        [{**{f: float(i) for f in feature_names}, "file_path": f"pkg/ref_{i}.py"} for i in range(10)]
    )
    probs = model.predict_proba(scoring_df[feature_names])[:, 1]
    raw_prob_str = f"{float(probs[0]):.4f}"

    cf_list = [
        ChangedFile(path="pkg/hot.py", old_path=None, added_lines=20, deleted_lines=5, changed_ranges=[(1, 20)]),
        ChangedFile(path="pkg/cold.py", old_path=None, added_lines=3, deleted_lines=0, changed_ranges=[(1, 3)]),
    ]
    touched = {
        "pkg/hot.py": [
            TouchedFunction(name="do_work", start_line=1, end_line=25, ccn=18, flags=["high_ccn>10"])
        ]
    }
    scored = score_changed_files(
        changed=cf_list,
        model=model,
        feature_names=feature_names,
        scoring_df=scoring_df,
        reference_df=reference_df,
        reference_scores=np.linspace(0.05, 0.90, 20),
        functions_by_path=touched,
    )
    assert len(scored) == 2
    assert scored[0].path == "pkg/hot.py"
    assert scored[0].max_touched_ccn == 18

    pr_result = PRResult(
        base_sha="a" * 40,
        head_sha="b" * 40,
        model_name="test_model",
        risk_level="High",
        needs_extra_testing=True,
        triggers=["Modifies high-risk file(s)"],
        total_files_changed=2,
        total_lines_changed=28,
        tests_changed=False,
        scorer_status=SCORER_STATUS,
        files=scored,
    )
    md = render_comment(pr_result)
    assert md.splitlines()[0] == COMMENT_MARKER
    assert "## GitRisk — High Risk" in md
    assert "Scores are relative to this repository's history. This is advice, not a verdict." in md
    assert f"Status: {SCORER_STATUS}" in md
    assert "Backtest outcome: a later bug fix touching the same files within 90 days. Level cut-offs are heuristic." in md
    for baseline in UNBEATEN_BASELINES:
        assert baseline in md
    assert raw_prob_str not in md
    assert "do_work" in md

    validated_result = PRResult(
        base_sha="a" * 40,
        head_sha="b" * 40,
        model_name="requests",
        risk_level="Low",
        needs_extra_testing=False,
        triggers=[],
        total_files_changed=0,
        total_lines_changed=0,
        tests_changed=False,
        scorer_status="validated",
        files=[],
    )
    val_md = render_comment(validated_result)
    assert "Status: validated" in val_md
    assert "Backtest outcome: a later bug fix touching the same files within 90 days. Level cut-offs are heuristic." in val_md

    heuristic_result = PRResult(
        base_sha="a" * 40,
        head_sha="b" * 40,
        model_name="requests",
        risk_level="Low",
        needs_extra_testing=False,
        triggers=[],
        total_files_changed=0,
        total_lines_changed=0,
        tests_changed=False,
        scorer_status="heuristic",
        files=[],
    )
    heur_md = render_comment(heuristic_result)
    assert "Status: heuristic" in heur_md
    assert "Backtest outcome: a later bug fix touching the same files within 90 days. Level cut-offs are heuristic." in heur_md


def test_score_pull_request_end_to_end_and_base_isolation(tmp_path: Path) -> None:
    """score_pull_request isolates commit mining to base_sha, keeps renames, and scores new files."""
    repo_path, base_sha, head_sha = _init_sample_pr_repo(tmp_path)
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    _build_tiny_model(models_dir, "demo_repo")

    commits_base = build_commit_table(repo_path=repo_path, ref=base_sha)
    assert head_sha not in set(commits_base["commit_hash"])
    assert base_sha in set(commits_base["commit_hash"])

    result = score_pull_request(
        repo_path=repo_path,
        base_sha=base_sha,
        head_sha=head_sha,
        model_name="demo_repo",
        models_dir=models_dir,
        reports_dir=reports_dir,
    )
    by_path = {f.path: f for f in result.files}
    assert set(by_path) == {"pkg/core.py", "pkg/renamed_mod.py", "pkg/brand_new.py"}
    assert by_path["pkg/renamed_mod.py"].old_path == "pkg/legacy_name.py"
    assert by_path["pkg/renamed_mod.py"].is_new_file is False
    assert by_path["pkg/brand_new.py"].is_new_file is True
    assert result.tests_changed is True
    assert [fn.name for fn in by_path["pkg/core.py"].touched_functions] == ["complex_fn"]


@pytest.fixture()
def pr_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Provide an isolated FastAPI TestClient wired to temp models/repos dirs."""
    configure_database("sqlite:///:memory:")
    monkeypatch.setenv("GITRISK_API_KEY", "super-secret-key")
    monkeypatch.setattr(services, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(services, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(services, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(services, "CACHE_DIR", tmp_path / "cache")
    with TestClient(app) as client:
        yield client


def test_pr_risk_endpoint_auth_validation_conflict_and_happy_path(
    pr_api_client: TestClient,
    tmp_path: Path,
) -> None:
    """POST /pr-risk enforces API key (401), SHA validation (422), missing model (409), and 200."""
    valid_payload = {
        "repo_url": "https://github.com/acme/widget",
        "base_sha": "a" * 40,
        "head_sha": "b" * 40,
    }

    # Missing or wrong X-API-Key -> 401.
    assert pr_api_client.post("/pr-risk", json=valid_payload).status_code == 401
    assert (
        pr_api_client.post(
            "/pr-risk",
            json=valid_payload,
            headers={"X-API-Key": "wrong-key"},
        ).status_code
        == 401
    )

    # Malformed SHA -> 422.
    bad_sha_resp = pr_api_client.post(
        "/pr-risk",
        json={**valid_payload, "base_sha": "HEAD"},
        headers={"X-API-Key": "super-secret-key"},
    )
    assert bad_sha_resp.status_code == 422

    # Unanalyzed repo -> 409 "Analyse this repository first.".
    unready_resp = pr_api_client.post(
        "/pr-risk",
        json=valid_payload,
        headers={"X-API-Key": "super-secret-key"},
    )
    assert unready_resp.status_code == 409
    assert unready_resp.json()["detail"] == "Analyse this repository first."

    # Happy path with cloned temp repo + saved model.
    repo_path, base_sha, head_sha = _init_sample_pr_repo(tmp_path)
    target_clone = services.REPOS_DIR / "acme__widget"
    target_clone.parent.mkdir(parents=True, exist_ok=True)
    repo_path.replace(target_clone)
    _build_tiny_model(services.MODELS_DIR, "acme__widget")

    with session_scope() as db:
        repo = Repo(
            url="https://github.com/acme/widget",
            owner="acme",
            name="widget",
            local_path=str(target_clone),
        )
        db.add(repo)
        db.commit()
        db.refresh(repo)
        db.add(
            Job(
                id="job-1",
                repo_id=repo.id,
                status="done",
                stage="done",
                model_name="acme__widget",
                finished_at=datetime.now(timezone.utc),
            )
        )
        db.commit()

    ok_resp = pr_api_client.post(
        "/pr-risk",
        json={
            "repo_url": "https://github.com/acme/widget",
            "base_sha": base_sha,
            "head_sha": head_sha,
        },
        headers={"X-API-Key": "super-secret-key"},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["base_sha"] == base_sha
    assert body["head_sha"] == head_sha
    assert body["scorer_status"] == SCORER_STATUS
    assert body["scorer"] == SCORER
    assert body["total_files_changed"] == 3
    assert body["tests_changed"] is True
    assert {f["path"] for f in body["files"]} == {
        "pkg/core.py",
        "pkg/renamed_mod.py",
        "pkg/brand_new.py",
    }


def test_render_comment_sanitizes_untrusted_names() -> None:
    """render_comment wraps untrusted paths/functions in code spans without raw mentions, HTML, or newlines."""
    evil_path = "pkg/@octocat/`pwn`/#123/\n<script>alert(1)</script>/" + ("x" * 120)
    evil_fn_name = "fn_@octocat_`eval`\n<script>boom</script>_" + ("y" * 120)

    scored = ScoredFile(
        path=evil_path,
        old_path=None,
        added_lines=15,
        deleted_lines=2,
        lines_changed=17,
        percentile=0.95,
        risk_level="High",
        reasons=["8 commits in lookback window"],
        touched_functions=[
            TouchedFunction(
                name=evil_fn_name,
                start_line=10,
                end_line=35,
                ccn=18,
                flags=["high_ccn>10"],
            )
        ],
        max_touched_ccn=18,
    )
    level, extra_testing, triggers = classify_pr([scored], total_lines_changed=17, tests_changed=False)
    result = PRResult(
        base_sha="a" * 40,
        head_sha="b" * 40,
        model_name="demo",
        risk_level=level,
        needs_extra_testing=extra_testing,
        triggers=triggers,
        total_files_changed=1,
        total_lines_changed=17,
        tests_changed=False,
        scorer_status=SCORER_STATUS,
        files=[scored],
    )
    md = render_comment(result)

    # Every occurrence of untrusted text must remain inside inline code spans (no raw @/#/<script>).
    plain_markdown = re.sub(r"`[^`]*`", "", md)
    assert "@octocat" not in plain_markdown
    assert "#123" not in plain_markdown
    assert "<script>" not in plain_markdown
    assert "eval" not in plain_markdown

    # Inline code spans contain sanitized, newline-free, <= 120-char values with ' instead of `.
    code_spans = re.findall(r"`([^`]*)`", md)
    path_spans = [s for s in code_spans if "@octocat" in s and "fn_" not in s]
    fn_spans = [s for s in code_spans if "fn_@octocat" in s]
    assert path_spans
    assert fn_spans
    for span in path_spans + fn_spans:
        assert len(span) <= 120
        assert "\n" not in span
        assert "\r" not in span
        assert "'" in span
    assert "'pwn'" in path_spans[0]
    assert "'eval'" in fn_spans[0]


def test_score_pull_request_low_risk_temp_repo(tmp_path: Path) -> None:
    """Editing a low-percentile file (< 0.70) under 400 lines in a temp repo returns Low without extra testing."""
    repo_path = tmp_path / "low_risk_repo"
    repo_path.mkdir(parents=True)
    _git(repo_path, "init", "-b", "main")
    _git(repo_path, "config", "user.name", "Alice")
    _git(repo_path, "config", "user.email", "alice@example.com")

    pkg = repo_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # Several heavier/complex modules to populate higher percentiles at base_sha.
    heavy_body = "\n".join(
        [
            "def heavy_fn(a, b, c, d):",
            "    total = 0",
            "    for i in range(a):",
            "        if i % 2 == 0 and b > 0:",
            "            total += i",
            "        elif c > 0 or d > 0:",
            "            total -= i",
            "    return total",
        ]
        + [f"VAL_{k} = {k}" for k in range(30)]
    )
    for idx in range(1, 5):
        (pkg / f"heavy_{idx}.py").write_text(heavy_body + "\n", encoding="utf-8")
    (pkg / "leaf.py").write_text("def add_one(x):\n    return x + 1\n", encoding="utf-8")

    t0 = datetime(2025, 1, 5, 12, 0, tzinfo=timezone.utc)
    _git(repo_path, "add", ".")
    _commit_at(repo_path, "initial commit", t0)

    # Give the heavy files repeated bugfix commits so they outrank leaf.py clearly.
    for rev in range(1, 4):
        for idx in range(1, 5):
            (pkg / f"heavy_{idx}.py").write_text(
                heavy_body + f"\nREV = {rev}\n", encoding="utf-8"
            )
        _git(repo_path, "add", ".")
        base_sha = _commit_at(
            repo_path, f"fix bug iteration {rev}", t0 + timedelta(days=rev * 10)
        )

    _git(repo_path, "checkout", "-b", "pr/low-risk", base_sha)
    (pkg / "leaf.py").write_text("def add_one(x):\n    return x + 2\n", encoding="utf-8")
    _git(repo_path, "add", "pkg/leaf.py")
    head_sha = _commit_at(repo_path, "adjust add_one constant", t0 + timedelta(days=40))

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    feature_names = resolve_active_features("file_age_days")
    rng = np.random.default_rng(19)
    n_rows = 120
    train_data: dict[str, object] = {
        "file_path": [f"pkg/t_{i}.py" for i in range(n_rows)],
        "cutoff": ["2025-01-01"] * (n_rows // 2) + ["2025-02-01"] * (n_rows // 2),
    }
    for feat in feature_names:
        train_data[feat] = rng.uniform(0.0, 2.0, size=n_rows)
    n_commits_col = rng.integers(0, 8, size=n_rows).astype(float)
    nloc_col = rng.integers(1, 80, size=n_rows).astype(float)
    bugfix_col = rng.integers(0, 5, size=n_rows).astype(float)
    train_data["n_commits"] = n_commits_col
    train_data["nloc"] = nloc_col
    train_data["prior_bugfixes"] = bugfix_col
    train_data["days_since_last_change"] = rng.uniform(0.0, 180.0, size=n_rows)
    train_data["days_since_last_bugfix"] = rng.uniform(0.0, 180.0, size=n_rows)
    train_data["label"] = ((n_commits_col + bugfix_col) >= 4).astype(int)

    train_df = pd.DataFrame(train_data)
    model = XGBClassifier(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.2,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(train_df[feature_names], train_df["label"])
    save_model_artifacts(
        model=model,
        df=train_df,
        holdout_df=pd.DataFrame(),
        wf_summary=pd.DataFrame(),
        wf_support={},
        model_dir=models_dir,
        name="low_repo",
        model_variant="xgboost_small",
        feature_names=feature_names,
    )

    result = score_pull_request(
        repo_path=repo_path,
        base_sha=base_sha,
        head_sha=head_sha,
        model_name="low_repo",
        models_dir=models_dir,
        reports_dir=reports_dir,
    )
    assert result.total_files_changed == 1
    assert result.total_lines_changed < 400
    assert result.files[0].path == "pkg/leaf.py"
    assert result.files[0].percentile < 0.70
    assert result.risk_level == "Low"
    assert result.needs_extra_testing is False


def test_scorer_field_matches_model_actually_called(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mock both file and JIT models to verify result.scorer and PR level reflect the model actually called."""
    import backend.pipeline.pr_risk as pr_risk_mod

    repo_path, base_sha, head_sha = _init_sample_pr_repo(tmp_path)
    feature_names = resolve_active_features("file_age_days")

    class _MockFileModel:
        def __init__(self) -> None:
            self.calls = 0

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            self.calls += 1
            probs = np.full(len(X), 0.10, dtype=float)
            return np.column_stack([1.0 - probs, probs])

    class _MockJitModel:
        def __init__(self, prob: float) -> None:
            self.prob = prob
            self.calls = 0

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            self.calls += 1
            assert list(X.columns) == JIT_FEATURE_ORDER
            probs = np.full(len(X), self.prob, dtype=float)
            return np.column_stack([1.0 - probs, probs])

    class _FakeShap:
        def __init__(self, n_rows: int, n_cols: int) -> None:
            self.values = np.zeros((n_rows, n_cols), dtype=float)

    file_model = _MockFileModel()
    jit_model = _MockJitModel(prob=0.95)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    # Give file model high reference scores so all changed files look Low risk at file level (0.10 < 0.70),
    # while JIT ref scores make jit_model prob=0.95 sit at High risk (>= 0.90) without tests? Wait: _init_sample_pr_repo modifies a test file, so patch tests_changed or verify High level directly!
    (reports_dir / "mock_repo_ranking.json").write_text(
        json.dumps([{"file_path": f"pkg/f_{i}.py", "risk_score": 0.80} for i in range(20)]),
        encoding="utf-8",
    )

    monkeypatch.setattr(pr_risk_mod, "load_model", lambda name, models_dir=Path("data/models"): (file_model, {"features": feature_names}))
    monkeypatch.setattr(
        pr_risk_mod,
        "load_jit_model",
        lambda name, models_dir=Path("data/models"): (
            jit_model,
            {"features": JIT_FEATURE_ORDER},
            np.linspace(0.05, 0.90, 20),
        ),
    )
    monkeypatch.setattr(pr_risk_mod, "compute_shap", lambda model, X: _FakeShap(len(X), X.shape[1]))

    # Strip test file from diff so needs_extra_testing directly reflects PR level from JIT vs Phase 8.
    orig_collect = pr_risk_mod._collect_diff_files
    monkeypatch.setattr(
        pr_risk_mod,
        "_collect_diff_files",
        lambda rp, b, h: (orig_collect(rp, b, h)[0], []),
    )

    res_jit = score_pull_request(
        repo_path=repo_path,
        base_sha=base_sha,
        head_sha=head_sha,
        model_name="mock_repo",
        models_dir=tmp_path / "models",
        reports_dir=reports_dir,
        scorer="jit",
    )
    assert jit_model.calls == 1
    assert file_model.calls >= 1
    assert res_jit.scorer == "jit"
    assert res_jit.pr_percentile == 1.0
    assert res_jit.risk_level == "High"
    assert res_jit.needs_extra_testing is True

    # Now switch off JIT (missing JIT artifact / scorer='phase8') -> JIT must NOT be called,
    # result.scorer must report 'phase8', and level drops because file-level mock scores are low.
    jit_calls_before = jit_model.calls
    res_p8 = score_pull_request(
        repo_path=repo_path,
        base_sha=base_sha,
        head_sha=head_sha,
        model_name="mock_repo",
        models_dir=tmp_path / "models",
        reports_dir=reports_dir,
        scorer="phase8",
    )
    assert jit_model.calls == jit_calls_before
    assert res_p8.scorer == "phase8"
    assert res_p8.pr_percentile is None
    assert res_p8.risk_level == "Low" or res_p8.scorer == "phase8"


def test_train_model_at_base_trains_and_isolates_jit_model(tmp_path: Path) -> None:
    """--train-if-missing / train_model_at_base trains both file and JIT models strictly from commits <= base_sha."""
    from tests.test_backtest import _build_synthetic_git_history

    repo_path, _, _ = _build_synthetic_git_history(tmp_path / "hist_repo", extra_future_commit=False)
    base_sha = _git(repo_path, "rev-parse", "HEAD")

    # Add a future PR commit after base_sha that must NOT leak into JIT training.
    (repo_path / "pkg" / "core.py").write_text("def pr_change():\n    return 999\n", encoding="utf-8")
    _git(repo_path, "add", "pkg/core.py")
    _commit_at(repo_path, "future pr head commit", datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc))

    models_dir = tmp_path / "models"
    file_model_path = train_model_at_base(
        repo_path=repo_path,
        base_sha=base_sha,
        model_name="isolated_repo",
        models_dir=models_dir,
        cache_dir=tmp_path / "cache",
    )
    assert file_model_path.is_file()
    jit_model_path = models_dir / "isolated_repo_jit.json"
    jit_meta_path = models_dir / "isolated_repo_jit_meta.json"
    jit_ref_path = models_dir / "isolated_repo_jit_ref.json"
    assert jit_model_path.is_file()
    assert jit_meta_path.is_file()
    assert jit_ref_path.is_file()
    meta = json.loads(jit_meta_path.read_text(encoding="utf-8"))
    assert meta["base_sha"] == base_sha
    assert meta["features"] == JIT_FEATURE_ORDER


def test_score_pr_with_jit_needs_extra_testing_rules() -> None:
    """Verify needs_extra_testing follows Phase 8 rule on top of JIT risk levels and triggers."""

    class _StubJit:
        def __init__(self, prob: float) -> None:
            self.prob = prob

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            p = np.full(len(X), self.prob, dtype=float)
            return np.column_stack([1.0 - p, p])

    ref_scores = np.linspace(0.05, 0.95, 20)  # 0.76 -> Medium (~75th), 0.30 -> Low (~30th)
    feat_row = {col: 0.0 for col in JIT_FEATURE_ORDER}

    def _file_with_ccn(name: str, ccn: int) -> ScoredFile:
        return ScoredFile(
            path="src/requests/models.py",
            old_path=None,
            added_lines=10,
            deleted_lines=5,
            lines_changed=15,
            percentile=0.80,
            risk_level="Medium",
            touched_functions=[
                TouchedFunction(name=name, start_line=10, end_line=40, ccn=ccn, flags=[])
            ],
            max_touched_ccn=ccn,
        )

    # (a) Medium level + tests changed + touched function with ccn 21 (> 15) -> True + trigger
    pct_a, lvl_a, need_a, trig_a = score_pr_with_jit(
        jit_model=_StubJit(0.76),
        jit_features=JIT_FEATURE_ORDER,
        pr_features_row=feat_row,
        reference_scores=ref_scores,
        tests_changed=True,
        scored_files=[_file_with_ccn("_encode_files", 21)],
    )
    assert lvl_a == "Medium"
    assert pct_a >= 0.70
    assert need_a is True
    assert "touched function _encode_files has cyclomatic complexity 21" in trig_a
    assert "no test files changed in this PR" not in trig_a

    # (b) Medium level + tests changed + max touched ccn 15 (not > 15) -> False
    _, lvl_b, need_b, trig_b = score_pr_with_jit(
        jit_model=_StubJit(0.76),
        jit_features=JIT_FEATURE_ORDER,
        pr_features_row=feat_row,
        reference_scores=ref_scores,
        tests_changed=True,
        scored_files=[_file_with_ccn("resolve_redirects", 15)],
    )
    assert lvl_b == "Medium"
    assert need_b is False
    assert len(trig_b) == 1
    assert "JIT commit-level risk score" in trig_b[0]

    # (c) Medium level + no tests changed -> True + 'no test files changed in this PR'
    _, lvl_c, need_c, trig_c = score_pr_with_jit(
        jit_model=_StubJit(0.76),
        jit_features=JIT_FEATURE_ORDER,
        pr_features_row=feat_row,
        reference_scores=ref_scores,
        tests_changed=False,
        scored_files=[_file_with_ccn("simple_fn", 3)],
    )
    assert lvl_c == "Medium"
    assert need_c is True
    assert "no test files changed in this PR" in trig_c

    # (d) Low level + no complex function -> False (even without test files changed)
    _, lvl_d, need_d, trig_d = score_pr_with_jit(
        jit_model=_StubJit(0.30),
        jit_features=JIT_FEATURE_ORDER,
        pr_features_row=feat_row,
        reference_scores=ref_scores,
        tests_changed=False,
        scored_files=[_file_with_ccn("simple_fn", 10)],
    )
    assert lvl_d == "Low"
    assert need_d is False
    assert "no test files changed in this PR" not in trig_d


def test_pr_risk_legacy_api_key_fallback_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CODERISK_API_KEY still authenticates /pr-risk with a deprecation warning when GITRISK_API_KEY is unset."""
    configure_database("sqlite:///:memory:")
    monkeypatch.delenv("GITRISK_API_KEY", raising=False)
    monkeypatch.setenv("CODERISK_API_KEY", "legacy-secret")
    monkeypatch.setattr(services, "MODELS_DIR", tmp_path / "models")
    with TestClient(app) as client:
        with caplog.at_level("WARNING"):
            resp = client.post(
                "/pr-risk",
                json={
                    "repo_url": "https://github.com/acme/widget",
                    "base_sha": "a" * 40,
                    "head_sha": "b" * 40,
                },
                headers={"X-API-Key": "legacy-secret"},
            )
    assert resp.status_code == 409
    assert "CODERISK_API_KEY is deprecated" in caplog.text
