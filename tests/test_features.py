from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess

import pandas as pd
import pytest

from backend.pipeline.features import build_feature_table, is_excluded


def _git_commit_at(
    repo: Path,
    args: list[str],
    iso_date: str,
    author_name: str,
    author_email: str,
) -> None:
    """Run a git command inside repo with explicit commit dates and author identity."""
    env = os.environ.copy()
    env["GIT_AUTHOR_DATE"] = iso_date
    env["GIT_COMMITTER_DATE"] = iso_date
    env["GIT_AUTHOR_NAME"] = author_name
    env["GIT_AUTHOR_EMAIL"] = author_email
    env["GIT_COMMITTER_NAME"] = author_name
    env["GIT_COMMITTER_EMAIL"] = author_email
    result = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")


def _commit_file(
    repo: Path,
    rel_path: str,
    content: str,
    message: str,
    iso_date: str,
    author_name: str,
    author_email: str,
) -> None:
    """Write a file inside repo, stage it, and commit it at iso_date."""
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git_commit_at(repo, ["add", rel_path], iso_date, author_name, author_email)
    _git_commit_at(
        repo,
        ["commit", "-m", message],
        iso_date,
        author_name,
        author_email,
    )


def _create_sample_repo(repo: Path) -> Path:
    """Create a 3-file, 6-commit repository with known dates across a cutoff."""
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")

    # 1. Quiet file added BEFORE the 180-day lookback window (never touched again).
    _commit_file(
        repo,
        "pkg/quiet.py",
        "def quiet_fn(x):\n    return x\n",
        "Add quiet module",
        "2022-03-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    # 2. Active file added in lookback window by Alice (3 lines added).
    _commit_file(
        repo,
        "pkg/active.py",
        "def calc(a, b):\n    if a > 0:\n        return a + b\n    return b\n",
        "Add active module",
        "2022-08-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    # 3. Active file modified in lookback window by Bob (+2 added, -1 deleted => churn 3).
    _commit_file(
        repo,
        "pkg/active.py",
        "def calc(a, b):\n    if a > 0:\n        total = a + b\n        return total\n    return b\n",
        "Refine active module",
        "2022-10-15T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    # 4. Helper file added in last 30 days before cutoff by Alice (2 lines added).
    _commit_file(
        repo,
        "pkg/helper.py",
        "def greet(name):\n    return f'hi {name}'\n",
        "Add helper module",
        "2022-12-20T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    # 5. Commit right ON the cutoff timestamp (must NOT be counted as strictly before cutoff).
    _commit_file(
        repo,
        "pkg/active.py",
        "def calc(a, b):\n    return 0\n",
        "Exact cutoff commit",
        "2023-01-01T00:00:00+00:00",
        "Mallory",
        "mallory@example.com",
    )

    # 6. Post-cutoff commit (must NOT leak into history or complexity features).
    _commit_file(
        repo,
        "pkg/quiet.py",
        "def quiet_fn(x):\n    if x:\n        return x + 1\n    return 0\n",
        "Post-cutoff change to quiet",
        "2023-02-01T10:00:00+00:00",
        "Charlie",
        "charlie@example.com",
    )
    return repo


def test_build_feature_table_history_and_no_leakage(tmp_path: Path) -> None:
    """Verify exact history counts, zero-filled quiet files, and strict cutoff isolation."""
    repo = _create_sample_repo(tmp_path / "sample repo")
    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    df = build_feature_table(repo_path=repo, cutoff=cutoff, lookback_days=180)
    assert len(df) == 3
    by_file = df.set_index("file_path")

    # pkg/active.py: 2 commits in window (Alice +4, Bob +2/-1 => churn 4 + 3 = 7, 2 authors).
    active = by_file.loc["pkg/active.py"]
    assert active["n_commits"] == 2
    assert active["n_authors"] == 2
    assert active["lines_added"] == 6
    assert active["lines_deleted"] == 1
    assert active["churn"] == 7
    assert active["commits_last_30d"] == 0
    # Snapshot complexity must match commit #3 (5 lines), not commit #5 (2 lines).
    assert active["nloc"] == 5

    # pkg/helper.py: 1 commit inside last 30 days by Alice (2 lines added).
    helper = by_file.loc["pkg/helper.py"]
    assert helper["n_commits"] == 1
    assert helper["n_authors"] == 1
    assert helper["churn"] == 2
    assert helper["commits_last_30d"] == 1
    assert helper["churn_last_30d"] == 2

    # pkg/quiet.py: no commits in 180-day window and post-cutoff commit must not count.
    quiet = by_file.loc["pkg/quiet.py"]
    assert quiet["n_commits"] == 0
    assert quiet["n_authors"] == 0
    assert quiet["churn"] == 0
    assert quiet["days_since_last_change"] == pytest.approx(180.0)
    # Complexity must reflect the pre-cutoff 2-line version, not the post-cutoff 4-line edit.
    assert quiet["nloc"] == 2


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("requests/models.py", False),
        ("src/pkg/core.py", False),
        ("tests/foo.py", True),
        ("requests/tests/foo.py", True),
        ("requests/packages/urllib3/pool.py", True),
        ("vendor/lib.py", True),
        ("_vendor/lib.py", True),
        ("third_party/mod.py", True),
        ("test_requests.py", True),
        ("pkg/models_test.py", True),
        ("setup.py", True),
        ("pkg/conftest.py", True),
    ],
)
def test_is_excluded(path: str, expected: bool) -> None:
    """Verify vendored directories, test paths, and config filenames are excluded."""
    assert is_excluded(path) is expected


def test_new_bugfix_and_ratio_features_no_leakage(tmp_path: Path) -> None:
    """Verify bugfixes_last_90d, days_since_last_bugfix cap, and churn ratio features."""
    repo = tmp_path / "bugfix features repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")

    # File A: bug fix 10 days before cutoff (inside 90d window).
    _commit_file(
        repo,
        "pkg/recent_fix.py",
        "def f(x):\n    return x\n",
        "Add recent_fix",
        "2022-12-10T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/recent_fix.py",
        "def f(x):\n    return x + 1\n",
        "Fix crash in recent_fix",
        "2022-12-22T00:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    # File B: non-bugfix commit only before cutoff, plus a bugfix commit AFTER cutoff.
    _commit_file(
        repo,
        "pkg/no_pre_fix.py",
        "def g():\n    return 1\n",
        "Add no_pre_fix",
        "2022-08-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/no_pre_fix.py",
        "def g():\n    return 2\n",
        "Fix bug after cutoff",
        "2023-01-10T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    df = build_feature_table(repo_path=repo, cutoff=cutoff, lookback_days=180)
    by_file = df.set_index("file_path")

    recent = by_file.loc["pkg/recent_fix.py"]
    assert recent["prior_bugfixes"] == 1
    assert recent["bugfixes_last_90d"] == 1
    assert recent["days_since_last_bugfix"] == pytest.approx(10.0)
    assert recent["churn_per_nloc"] == pytest.approx(recent["churn"] / max(recent["nloc"], 1))
    assert recent["recent_churn_share"] == pytest.approx(
        recent["churn_last_30d"] / max(recent["churn"], 1)
    )

    no_pre = by_file.loc["pkg/no_pre_fix.py"]
    assert no_pre["prior_bugfixes"] == 0
    assert no_pre["bugfixes_last_90d"] == 0
    assert no_pre["days_since_last_bugfix"] == pytest.approx(180.0)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("benchmark/run.py", True),
        ("benchmarks/suite.py", True),
        ("example/hello.py", True),
        ("examples/demo.py", True),
        ("doc/conf.py", True),
        ("docs/gen.py", True),
        ("demo/app.py", True),
        ("demos/showcase.py", True),
        ("sample/a.py", True),
        ("samples/b.py", True),
        ("tutorial/intro.py", True),
        ("tutorials/step1.py", True),
        ("pkg/benchmark_helper.py", False),
        ("pkg/example_utils.py", False),
    ],
)
def test_is_excluded_whole_path_part_directories(path: str, expected: bool) -> None:
    """Whole-path-part directory exclusions reject non-production directories only."""
    assert is_excluded(path) is expected


def test_six_new_features_and_post_cutoff_isolation(tmp_path: Path) -> None:
    """New pre-cutoff features match hand-computed values and ignore commits >= cutoff."""
    from backend.pipeline.features import build_feature_table_from_commits
    from backend.pipeline.mine import build_commit_table, list_snapshot_blobs

    repo = tmp_path / "new features repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")

    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    new_cols = [
        "top_author_share",
        "n_authors_last_90d",
        "churn_last_90d",
        "churn_trend",
        "bugfix_commit_ratio",
        "n_cochanged_files",
    ]

    # 1. >90d before cutoff (inside 180d lookback): Alice adds pkg/main.py + pkg/a.py together.
    (repo / "pkg").mkdir(parents=True, exist_ok=True)
    (repo / "pkg/main.py").write_text("def run(x):\n    return x\n", encoding="utf-8")
    (repo / "pkg/a.py").write_text("def helper_a():\n    return 1\n", encoding="utf-8")
    _git_commit_at(repo, ["add", "pkg/main.py", "pkg/a.py"], "2022-08-01T10:00:00+00:00", "Alice", "alice@example.com")
    _git_commit_at(repo, ["commit", "-m", "Add main and a"], "2022-08-01T10:00:00+00:00", "Alice", "alice@example.com")

    # 2. Old quiet file >90d before cutoff, untouched in last 90d.
    _commit_file(
        repo,
        "pkg/stale.py",
        "def stale():\n    return 0\n",
        "Add stale module",
        "2022-08-05T10:00:00+00:00",
        "Carol",
        "carol@example.com",
    )

    # 3. Inside [cutoff-90d, cutoff-30d): Bob bug-fix touching pkg/main.py (+2, -1 => 3) and pkg/b.py.
    (repo / "pkg/main.py").write_text("def run(x):\n    if x is None:\n        return 0\n", encoding="utf-8")
    (repo / "pkg/b.py").write_text("def helper_b():\n    return 2\n", encoding="utf-8")
    _git_commit_at(repo, ["add", "pkg/main.py", "pkg/b.py"], "2022-11-10T10:00:00+00:00", "Bob", "bob@example.com")
    _git_commit_at(repo, ["commit", "-m", "Fix crash in main"], "2022-11-10T10:00:00+00:00", "Bob", "bob@example.com")

    # 4. Inside [cutoff-30d, cutoff): Alice changes pkg/main.py (+2, -0 => 2).
    _commit_file(
        repo,
        "pkg/main.py",
        "def run(x):\n    if x is None:\n        return 0\n    # extra\n    return x\n",
        "Annotate run",
        "2022-12-20T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    commits_before = build_commit_table(repo)
    snap = "HEAD"
    blobs = list_snapshot_blobs(repo, snap, (".py",))
    fast_before, _ = build_feature_table_from_commits(
        repo_path=repo,
        commits_df=commits_before,
        cutoff=cutoff,
        lookback_days=180,
        snapshot_hash=snap,
        file_blobs=blobs,
    )
    legacy_before = build_feature_table(repo_path=repo, cutoff=cutoff, lookback_days=180)

    by_fast = fast_before.set_index("file_path")
    by_legacy = legacy_before.set_index("file_path")

    main_row = by_fast.loc["pkg/main.py"]
    assert main_row["top_author_share"] == pytest.approx(2.0 / 3.0)
    assert main_row["n_authors_last_90d"] == 2
    assert main_row["churn_last_90d"] == 5
    assert main_row["churn_trend"] == pytest.approx(2.0 / (5.0 + 1.0))
    assert main_row["bugfix_commit_ratio"] == pytest.approx(1.0 / 3.0)
    assert main_row["n_cochanged_files"] == 2

    stale_row = by_fast.loc["pkg/stale.py"]
    assert stale_row["top_author_share"] == pytest.approx(1.0)
    assert stale_row["n_authors_last_90d"] == 0
    assert stale_row["churn_last_90d"] == 0
    assert stale_row["churn_trend"] == pytest.approx(0.0)
    assert stale_row["bugfix_commit_ratio"] == pytest.approx(0.0)
    assert stale_row["n_cochanged_files"] == 0

    for col in new_cols:
        assert by_legacy.loc["pkg/main.py", col] == pytest.approx(main_row[col])
        assert by_legacy.loc["pkg/stale.py", col] == pytest.approx(stale_row[col])

    # Now add commits AT cutoff (exact equality) and AFTER cutoff touching new co-changed files.
    (repo / "pkg/main.py").write_text("def run(x):\n    return 999\n", encoding="utf-8")
    (repo / "pkg/future.py").write_text("def fut():\n    return 1\n", encoding="utf-8")
    _git_commit_at(repo, ["add", "pkg/main.py", "pkg/future.py"], "2023-01-01T00:00:00+00:00", "Dave", "dave@example.com")
    _git_commit_at(repo, ["commit", "-m", "Fix at exact cutoff"], "2023-01-01T00:00:00+00:00", "Dave", "dave@example.com")
    _commit_file(
        repo,
        "pkg/main.py",
        "def run(x):\n    return 1000\n",
        "Fix after cutoff",
        "2023-01-15T10:00:00+00:00",
        "Eve",
        "eve@example.com",
    )

    commits_after = build_commit_table(repo)
    fast_after, _ = build_feature_table_from_commits(
        repo_path=repo,
        commits_df=commits_after,
        cutoff=cutoff,
        lookback_days=180,
    )
    by_after = fast_after.set_index("file_path")
    for col in new_cols:
        assert by_after.loc["pkg/main.py", col] == pytest.approx(main_row[col])
        assert by_after.loc["pkg/stale.py", col] == pytest.approx(stale_row[col])


def test_zero_function_file_sets_nan_complexity_and_has_functions_zero(tmp_path: Path) -> None:
    """Files with n_functions == 0 produce NaN per-function complexity and has_functions == 0."""
    from backend.pipeline.features import (
        FLOAT_COMPLEXITY_COLUMNS,
        build_feature_table_from_commits,
    )
    from backend.pipeline.mine import build_commit_table

    repo = tmp_path / "zero fn repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")

    _commit_file(
        repo,
        "pkg/constants.py",
        "VERSION = '1.0'\nMAX_ITEMS = 100\n",
        "Add constants module",
        "2022-09-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/logic.py",
        "def add(a, b):\n    return a + b\n",
        "Add logic module",
        "2022-09-02T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    legacy_df = build_feature_table(repo_path=repo, cutoff=cutoff, lookback_days=180).set_index("file_path")
    commits_df = build_commit_table(repo)
    fast_df, _ = build_feature_table_from_commits(
        repo_path=repo,
        commits_df=commits_df,
        cutoff=cutoff,
        lookback_days=180,
    )
    fast_by_file = fast_df.set_index("file_path")

    for frame in (legacy_df, fast_by_file):
        const_row = frame.loc["pkg/constants.py"]
        assert const_row["n_functions"] == 0
        assert const_row["has_functions"] == 0
        for col in FLOAT_COMPLEXITY_COLUMNS:
            assert pd.isna(const_row[col]), f"Expected NaN for {col} when n_functions == 0"

        logic_row = frame.loc["pkg/logic.py"]
        assert logic_row["n_functions"] == 1
        assert logic_row["has_functions"] == 1
        for col in FLOAT_COMPLEXITY_COLUMNS:
            assert pd.notna(logic_row[col])
