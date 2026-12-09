from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import re

import pandas as pd
import pytest

from backend.pipeline import dataset as dataset_module
from backend.pipeline import features as features_module
from backend.pipeline.dataset import (
    build_dataset,
    clean_cache,
    inspect_file_labels,
    label_config_hash,
    make_cutoffs,
    write_cache_atomic,
)
from tests.test_features import _commit_file, _git_commit_at


def test_make_cutoffs_respects_bounds() -> None:
    """Generated UTC cutoffs must keep lookback and future windows inside bounds."""
    first = datetime(2022, 1, 1, tzinfo=timezone.utc)
    last = datetime(2023, 1, 1, tzinfo=timezone.utc)

    cutoffs = make_cutoffs(first, last, lookback_days=180, window_days=90, step_days=90)
    assert len(cutoffs) == 2
    for cutoff in cutoffs:
        assert cutoff.tzinfo == timezone.utc
        assert cutoff - timedelta(days=180) >= first
        assert cutoff + timedelta(days=90) <= last


def test_build_dataset_post_cutoff_label_and_no_prior_leakage(tmp_path: Path) -> None:
    """A fix commit after cutoff sets label=1 and never leaks into prior_bugfixes."""
    repo = tmp_path / "repo with spaces"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")

    # Pre-cutoff feature commits (no bug fix before cutoff).
    _commit_file(
        repo,
        "pkg/core.py",
        "def run(x):\n    return x\n",
        "Add core module",
        "2022-09-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/other.py",
        "def helper():\n    return 1\n",
        "Add other module",
        "2022-10-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    # Post-cutoff bug-fix commit inside [cutoff, cutoff + 90d).
    _commit_file(
        repo,
        "pkg/core.py",
        "def run(x):\n    if x is None:\n        return 0\n    return x\n",
        "Fix crash when input is None",
        "2023-01-15T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    df = build_dataset(
        repo_path=repo,
        cutoffs=[cutoff],
        lookback_days=180,
        window_days=90,
    )

    by_file = df.set_index("file_path")
    assert by_file.loc["pkg/core.py", "label"] == 1
    assert by_file.loc["pkg/core.py", "n_bugfix_commits"] == 1
    assert by_file.loc["pkg/core.py", "prior_bugfixes"] == 0

    assert by_file.loc["pkg/other.py", "label"] == 0
    assert by_file.loc["pkg/other.py", "n_bugfix_commits"] == 0
    assert by_file.loc["pkg/other.py", "prior_bugfixes"] == 0


def test_label_config_hash_changes_on_exclude_pattern(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """label_config_hash changes whenever EXCLUDE_PATTERN is modified."""
    original = label_config_hash()
    monkeypatch.setattr(
        dataset_module,
        "EXCLUDE_PATTERN",
        re.compile(r"\bcustom_exclude\b", re.IGNORECASE),
    )
    assert label_config_hash() != original


def test_label_config_hash_changes_on_issue_link_regex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """label_config_hash changes whenever ISSUE_LINK regex is modified."""
    original = label_config_hash()
    monkeypatch.setattr(
        dataset_module,
        "ISSUE_LINK",
        re.compile(r"\bfixes\s+#\d+", re.IGNORECASE),
    )
    assert label_config_hash() != original


def test_inspect_file_labels_pass(tmp_path: Path) -> None:
    """Independent git log check matches CSV n_bugfix_commits and reports PASS."""
    repo = tmp_path / "inspect repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")

    _commit_file(
        repo,
        "pkg/mod.py",
        "def fn(x):\n    return x\n",
        "Add mod",
        "2022-09-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/mod.py",
        "def fn(x):\n    return x + 1\n",
        "Fix bug in mod",
        "2023-01-20T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    cache_dir = tmp_path / "cache dir"
    df = build_dataset(
        repo_path=repo,
        cutoffs=[cutoff],
        lookback_days=180,
        window_days=90,
        cache_dir=cache_dir,
    )
    csv_path = tmp_path / "dataset.csv"
    df.to_csv(csv_path, index=False)

    passed, report = inspect_file_labels(
        repo_path=repo,
        csv_path=csv_path,
        file_path="pkg/mod.py",
        cutoff_date="2023-01-01",
        window_days=90,
        cache_dir=cache_dir,
    )
    assert passed is True
    assert "PASS" in report


def test_label_config_hash_changes_on_schema_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """label_config_hash changes when FEATURE_SCHEMA_VERSION is updated."""
    original = label_config_hash()
    monkeypatch.setattr(features_module, "FEATURE_SCHEMA_VERSION", 999)
    assert label_config_hash() != original


def test_label_config_hash_changes_on_excluded_dirs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """label_config_hash changes when EXCLUDED_DIRS is updated."""
    original = label_config_hash()
    monkeypatch.setattr(
        features_module,
        "EXCLUDED_DIRS",
        features_module.EXCLUDED_DIRS | {"generated_extras"},
    )
    assert label_config_hash() != original


def test_label_config_hash_changes_on_generated_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """label_config_hash changes when GENERATED_DATA_RULES is updated."""
    original = label_config_hash()
    monkeypatch.setattr(
        features_module,
        "GENERATED_DATA_RULES",
        features_module.GENERATED_DATA_RULES + (("extra_rule", lambda *_a: False),),
    )
    assert label_config_hash() != original


def test_build_dataset_drops_generated_data_before_labeling(tmp_path: Path) -> None:
    """Generated data tables are excluded during build_dataset before labels attach."""
    repo = tmp_path / "generated filter repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")

    _commit_file(
        repo,
        "pkg/real.py",
        "def run(x):\n    return x + 1\n",
        "Add real module",
        "2022-09-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/_emoji_codes.py",
        "EMOJI = {'a': 'b'}\n",
        "Add generated emoji codes",
        "2022-09-02T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "benchmarks/bench_run.py",
        "def bench():\n    return 1\n",
        "Add benchmark",
        "2022-09-03T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/_emoji_codes.py",
        "EMOJI = {'a': 'c'}\n",
        "Fix emoji code typo",
        "2023-01-10T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    df = build_dataset(repo_path=repo, cutoffs=[cutoff], lookback_days=180, window_days=90)
    assert list(df["file_path"]) == ["pkg/real.py"]


def test_write_cache_atomic_leaves_no_tmp(tmp_path: Path) -> None:
    """write_cache_atomic writes target CSV and leaves no .tmp file behind."""
    target = tmp_path / "cache sub" / "sample.csv"
    df = pd.DataFrame([{"file_path": "a.py", "label": 1}])
    write_cache_atomic(df, target)

    assert target.is_file()
    assert not target.with_suffix(".csv.tmp").exists()
    loaded = pd.read_csv(target)
    assert len(loaded) == 1


def test_stale_cache_missing_column_recomputed(tmp_path: Path) -> None:
    """A cached cutoff CSV missing required columns is ignored and recomputed."""
    repo = tmp_path / "recompute repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")
    _commit_file(
        repo,
        "pkg/mod.py",
        "def fn():\n    return 1\n",
        "Add mod",
        "2022-09-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    cutoff = datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    cache_dir = tmp_path / "cache"
    cache_file = dataset_module._cutoff_cache_path(
        cache_dir,
        repo.name,
        cutoff,
        lookback_days=180,
        window_days=90,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Write corrupted cache missing required feature columns.
    pd.DataFrame([{"file_path": "pkg/mod.py", "label": 0}]).to_csv(cache_file, index=False)

    df = build_dataset(
        repo_path=repo,
        cutoffs=[cutoff],
        lookback_days=180,
        window_days=90,
        cache_dir=cache_dir,
    )
    assert "n_commits" in df.columns
    assert "prior_bugfixes" in df.columns
    assert len(df) == 1
    reloaded = pd.read_csv(cache_file)
    assert "n_commits" in reloaded.columns


def test_clean_cache_dry_run_and_scope(tmp_path: Path) -> None:
    """clean_cache without --yes deletes nothing and lists only stale files of that repo."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    current_hash = label_config_hash()

    stale_a = cache_dir / "psf__requests__20220101T000000Z__lb180__w90__Ldeadbeef.csv"
    stale_old = cache_dir / "psf__requests__20220401T000000Z__lb180__w90.csv"
    current_a = cache_dir / f"psf__requests__20220701T000000Z__lb180__w90__L{current_hash}.csv"
    other_stale = cache_dir / "pallets__flask__20220101T000000Z__lb180__w90__Ldeadbeef.csv"
    outside_file = tmp_path / "psf__requests__outside.csv"

    for f in (stale_a, stale_old, current_a, other_stale, outside_file):
        f.write_text("file_path,label\na.py,0\n", encoding="utf-8")

    listed, total_bytes = clean_cache("psf__requests", cache_dir, delete=False)
    assert listed == [stale_a, stale_old]
    assert total_bytes == stale_a.stat().st_size + stale_old.stat().st_size
    assert stale_a.exists()
    assert stale_old.exists()
    assert current_a.exists()
    assert other_stale.exists()
    assert outside_file.exists()


def test_repo_diagnostics_flags_keywords_and_prefixes(tmp_path: Path) -> None:
    """summarize_repo_diagnostics flags >35%/<3% positive rates and detects keywords/prefixes."""
    from backend.pipeline.dataset import summarize_repo_diagnostics

    repo = tmp_path / "diag repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")
    _commit_file(
        repo,
        "pkg/big.py",
        "def run(x):\n    return x\n",
        "Fix crash in big",
        "2023-02-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )

    high_df = pd.DataFrame(
        [
            {"cutoff": "2023-01-01", "file_path": "pkg/big.py", "nloc": 80, "label": 1},
            {"cutoff": "2023-01-01", "file_path": "other/small.py", "nloc": 20, "label": 1},
        ]
    )
    high_diag = summarize_repo_diagnostics("high_repo", repo, high_df)
    assert "HIGH_POS_RATE(>35%)" in high_diag["flags"]
    assert high_diag["top_keywords"][0][0] == "fix"
    assert high_diag["large_prefixes"] == [("pkg", pytest.approx(0.80), 80)]

    low_df = pd.DataFrame(
        [{"cutoff": "2023-01-01", "file_path": "pkg/big.py", "nloc": 100, "label": 0}] * 40
    )
    low_diag = summarize_repo_diagnostics("low_repo", repo, low_df)
    assert "LOW_POS_RATE(<3%)" in low_diag["flags"]
