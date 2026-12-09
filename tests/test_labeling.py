from __future__ import annotations

from pathlib import Path

import pytest

from backend.pipeline.labeling import (
    ISSUE_LINK,
    classify_message,
    is_bug_fix,
    is_issue_linked,
    main as labeling_main,
)
from tests.test_features import _commit_file, _git_commit_at


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Fix crash when URL has no scheme", True),
        ("Fixes #1234", True),
        ("Resolve regression in redirect handling", True),
        ("Fix bug in cookie jar expiration", True),
        ("Handle exception when connection resets", True),
        ("Hotfix for SSL verification failure", True),
        ("Close #987 on timeout regression", True),
        ("Correct header parsing\n\nFixes #456 in session adapter", True),
        ("Fix revert behaviour in redirect handling", True),
        ("Catch raw socket errors", True),
        ("Assure session is closed on exception.", True),
        ("Fix typo in docs", False),
        ("Fix lint errors", False),
        ("Update README", False),
        ("Bump version to 2.0", False),
        ("Add support for proxies", False),
        ("Refactor session handling", False),
        ("Format code with black and isort", False),
        ("Update ci workflow for Python 3.11", False),
        ("Fix flake8 warning in models", False),
        ('Revert "Fix crash on redirect"', False),
        ('Revert "Call auth callable before encoding"', False),
        ("fix monthly download badge (#6507)", False),
        ("Grammar fix (#6133)", False),
        ("Fix spelling mistakes in comments", False),
        ("Fix docstring for Session.request", False),
        ("adding in pep8 fixes", False),
        ("Add the pytest .cache/ directory to .gitignore", False),
        ("HISTORY: replace n-dash to workaround pip bug", False),
        ("Fix redirect history handling in Session", True),
        ("", False),
    ],
)
def test_is_bug_fix(message: str, expected: bool) -> None:
    """Classify commit messages as bug fixes vs maintenance/feature work."""
    assert is_bug_fix(message) is expected


def test_classify_message_reason() -> None:
    """classify_message returns a reason containing the matched or excluded word."""
    is_fix, reason = classify_message("Catch raw socket errors")
    assert is_fix is True
    assert "errors" in reason

    is_excl, excl_reason = classify_message('Revert "Fix crash on redirect"')
    assert is_excl is False
    assert "Revert" in excl_reason


def test_audit_out_writes_utf8_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """audit --out creates parent dirs, prints to console, and writes a UTF-8 file."""
    repo = tmp_path / "audit repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")
    _commit_file(
        repo,
        "pkg/app.py",
        "def f():\n    return 1\n",
        "Fix crash in app — café",
        "2022-02-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/app.py",
        "def f():\n    return 2\n",
        "Update docs",
        "2022-03-01T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    out_path = tmp_path / "nested out" / "audit_report.txt"
    rc = labeling_main(["audit", str(repo), "--n", "5", "--out", str(out_path)])
    assert rc == 0
    assert out_path.is_file()

    captured = capsys.readouterr().out
    written = out_path.read_text(encoding="utf-8")
    assert "BUG FIX" in written
    assert "NOT BUG FIX" in written
    assert "Fix crash in app — café" in written
    assert written.strip() == captured.strip()


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Fixes #123", True),
        ("closes gh-45", True),
        ("Resolves psf/requests#12", True),
        ("Fix crash\n\nCloses https://github.com/o/r/issues/12", True),
        ("Add retries (#6507)", False),
        ("see #12", False),
        ("Merge pull request #9", False),
        ("Fixes the parser", False),
    ],
)
def test_issue_link_regex_and_strict_cases(message: str, expected: bool) -> None:
    """ISSUE_LINK matches explicit closing issue references and ignores bare PR/prose refs."""
    assert bool(ISSUE_LINK.search(message)) is expected
    if expected is False:
        assert is_issue_linked(message) is False


def test_strict_implies_broad_across_messages() -> None:
    """No commit message can be strict-positive without also being broad-positive."""
    samples = [
        "Fixes #123",
        "closes gh-45",
        "Resolves psf/requests#12",
        "Fix crash\n\nCloses https://github.com/o/r/issues/12",
        "Update docs\n\nFixes #123",
        'Revert "Fix crash"\n\nCloses #88',
        "Add feature\n\nBody line 2\nBody line 3\nCloses #99",
        "Add retries (#6507)",
        "Fixes the parser",
        "",
    ]
    for msg in samples:
        if is_issue_linked(msg):
            assert is_bug_fix(msg), f"Strict fix must also be broad fix: {msg!r}"


def test_audit_strict_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """audit-strict reports broad/strict counts and samples strict commits."""
    repo = tmp_path / "strict repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git_commit_at(repo, ["init"], "2022-01-01T10:00:00+00:00", "Setup", "s@example.com")
    _commit_file(
        repo,
        "pkg/a.py",
        "def a():\n    return 1\n",
        "Fix bug without issue link",
        "2022-02-01T10:00:00+00:00",
        "Alice",
        "alice@example.com",
    )
    _commit_file(
        repo,
        "pkg/b.py",
        "def b():\n    return 2\n",
        "Fix parser crash\n\nCloses #42",
        "2022-03-01T10:00:00+00:00",
        "Bob",
        "bob@example.com",
    )

    out_path = tmp_path / "audit_strict.txt"
    rc = labeling_main(
        ["audit-strict", str(repo), "--n", "30", "--seed", "7", "--out", str(out_path)]
    )
    assert rc == 0
    assert out_path.is_file()
    out_text = capsys.readouterr().out
    assert "Broad positives: 2 | Strict positives: 1 | strict/broad: 50.00%" in out_text
    assert "Closes #42" in out_text
    assert "pkg/b.py" in out_text
