from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from backend.pipeline import features as features_module
from backend.pipeline import labeling as labeling_module
from backend.pipeline import mine as mine_module
from backend.pipeline.dataset import (
    build_dataset,
    build_dataset_legacy,
    clean_cache,
    compare_datasets,
)
from backend.pipeline.features import (
    build_feature_table_from_commits,
    snapshot_commit,
)
from backend.pipeline.mine import (
    build_commit_table,
    extract_complexity_cached,
    list_snapshot_blobs,
)
from tests.test_features import _commit_file, _git_commit_at


def _build_rich_history_repo(repo: Path) -> Path:
    """Create a temp git repo with a rename, bug fix, merge commit, mass commit, and post-cutoff edit."""
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init", "-b", "main"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")

    # 1. Initial module with enough content for git -M rename detection.
    original_code = (
        "def compute_alpha(x):\n"
        "    if x > 0:\n"
        "        return x * 2\n"
        "    return 0\n\n"
        "def compute_beta(y):\n"
        "    return y + 10\n"
    )
    _commit_file(
        repo,
        "pkg/alpha.py",
        original_code,
        "Add alpha module",
        "2022-07-10T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    # 2. Helper module.
    _commit_file(
        repo,
        "pkg/helper.py",
        "def helper(v):\n    return v\n",
        "Add helper",
        "2022-08-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    # 3. Rename pkg/alpha.py -> pkg/renamed.py with a minor tweak.
    (repo / "pkg/alpha.py").unlink()
    renamed_code = original_code + "\ndef compute_gamma(z):\n    return z - 1\n"
    (repo / "pkg/renamed.py").write_text(renamed_code, encoding="utf-8")
    _git_commit_at(repo, ["add", "-A"], "2022-09-15T10:00:00+00:00", "Bob", "bob@example.com")
    _git_commit_at(
        repo,
        ["commit", "-m", "Rename alpha to renamed"],
        "2022-09-15T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    # 4. Bug-fix commit before cutoff.
    _commit_file(
        repo,
        "pkg/renamed.py",
        renamed_code + "\n# fixed edge case\n",
        "Fix crash in compute_alpha",
        "2022-11-15T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    # 5. Merge commit (must be ignored by --no-merges in both legacy and fast pipelines).
    _git_commit_at(repo, ["checkout", "-b", "feat"], "2022-11-20T10:00:00+00:00", "Bob", "bob@example.com")
    _commit_file(
        repo,
        "pkg/helper.py",
        "def helper(v):\n    return v + 1\n",
        "Branch tweak",
        "2022-11-21T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )
    _git_commit_at(repo, ["checkout", "main"], "2022-11-22T10:00:00+00:00", "Bob", "bob@example.com")
    _git_commit_at(
        repo,
        ["merge", "--no-ff", "feat", "-m", "Merge feature branch"],
        "2022-11-22T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    # 6. Mass commit touching 4 files (> monkeypatched MAX_FILES_PER_COMMIT=3).
    for idx in range(4):
        p = repo / f"pkg/mass_{idx}.py"
        p.write_text(f"def m{idx}():\n    return {idx}\n", encoding="utf-8")
    _git_commit_at(repo, ["add", "-A"], "2022-12-01T10:00:00+00:00", "Bob", "bob@example.com")
    _git_commit_at(
        repo,
        ["commit", "-m", "Fix mass reformat across 4 files"],
        "2022-12-01T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    # 7. Post-cutoff bug-fix commit (inside label window [2023-01-01, 2023-04-01)).
    _commit_file(
        repo,
        "pkg/helper.py",
        "def helper(v):\n    if v is None:\n        return 0\n    return v + 1\n",
        "Fix None crash in helper",
        "2023-02-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    return repo


def test_commit_table_and_equivalence_with_legacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-pass commit table captures renames/bugfixes/mass commits and matches legacy output."""
    monkeypatch.setattr(features_module, "MAX_FILES_PER_COMMIT", 3)
    monkeypatch.setattr(labeling_module, "MAX_FILES_PER_COMMIT", 3)
    monkeypatch.setattr(mine_module, "MAX_FILES_PER_COMMIT", 3)

    repo = _build_rich_history_repo(tmp_path / "mine repo")
    commits_df = build_commit_table(repo, cache_dir=tmp_path / "cache")

    # Merge commit must not appear; mass commit must be flagged.
    assert "Merge feature branch" not in set(commits_df["message_subject"])
    mass_rows = commits_df[commits_df["message_subject"] == "Fix mass reformat across 4 files"]
    assert len(mass_rows) == 4
    assert bool(mass_rows["is_mass_commit"].all()) is True

    rename_rows = commits_df[commits_df["message_subject"] == "Rename alpha to renamed"]
    assert len(rename_rows) == 1
    assert rename_rows.iloc[0]["old_path"] == "pkg/alpha.py"
    assert rename_rows.iloc[0]["file_path"] == "pkg/renamed.py"

    fix_rows = commits_df[commits_df["message_subject"] == "Fix crash in compute_alpha"]
    assert bool(fix_rows.iloc[0]["is_bug_fix"]) is True

    cutoffs = [
        datetime(2022, 10, 1, 0, 0, 0, tzinfo=timezone.utc),
        datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    ]
    fast_df = build_dataset(repo, cutoffs, lookback_days=180, window_days=90, cache_dir=None)
    legacy_df = build_dataset_legacy(repo, cutoffs, lookback_days=180, window_days=90, cache_dir=None)

    fast_csv = tmp_path / "fast.csv"
    legacy_csv = tmp_path / "legacy.csv"
    fast_df.to_csv(fast_csv, index=False)
    legacy_df.to_csv(legacy_csv, index=False)

    ok, report = compare_datasets(legacy_csv, fast_csv)
    assert ok is True, report


def test_lizard_cache_hits_on_second_run(tmp_path: Path) -> None:
    """Lizard SQLite cache records hits and 0 misses on the second run."""
    repo = _build_rich_history_repo(tmp_path / "lizard cache repo")
    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    commit_hash = snapshot_commit(repo, cutoff)
    blobs = list_snapshot_blobs(repo, commit_hash, (".py",))
    db_path = tmp_path / "cache" / "lizard.sqlite"

    df1, hits1, misses1 = extract_complexity_cached(repo, blobs, db_path=db_path)
    assert hits1 == 0
    assert misses1 == len(blobs)

    df2, hits2, misses2 = extract_complexity_cached(repo, blobs, db_path=db_path)
    assert hits2 == len(blobs)
    assert misses2 == 0
    pd.testing.assert_frame_equal(df1, df2)


def test_fast_features_strict_pre_cutoff_isolation(tmp_path: Path) -> None:
    """Fast feature builder never counts commits at or after cutoff."""
    repo = _build_rich_history_repo(tmp_path / "cutoff isolation repo")
    commits_df = build_commit_table(repo)

    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    # Add a commit right AT cutoff to confirm strict (< cutoff) enforcement.
    _commit_file(
        repo,
        "pkg/helper.py",
        "def helper(v):\n    return 999\n",
        "Exact cutoff fix",
        "2023-01-01T00:00:00+00:00",
        "Bob",
        "bob@example.com",
    )
    commits_df = build_commit_table(repo)
    feat_df, _ = build_feature_table_from_commits(repo, commits_df, cutoff, lookback_days=180)
    helper = feat_df.set_index("file_path").loc["pkg/helper.py"]
    # Only the 2022-08-01 and 2022-11-21 pre-cutoff commits should be counted.
    assert helper["n_commits"] == 2
    assert helper["prior_bugfixes"] == 0


def test_clean_cache_includes_commits_and_lizard_files(tmp_path: Path) -> None:
    """clean_cache finds and deletes commits and lizard cache files only for the given repo."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    c1 = cache_dir / "psf__requests_commits_abc_123.csv"
    l1 = cache_dir / "psf__requests_lizard_2.sqlite"
    other = cache_dir / "Textualize__rich_commits_abc_123.csv"
    for f in (c1, l1, other):
        f.write_text("x", encoding="utf-8")

    found, _ = clean_cache("psf__requests", cache_dir, delete=False)
    assert set(found) == {c1, l1}
    assert other.exists()
