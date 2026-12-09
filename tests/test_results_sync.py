from __future__ import annotations

from pathlib import Path
import shutil

import pytest

import scripts.check_results as check_results_mod
from backend.pipeline.features import FEATURE_SCHEMA_VERSION
from scripts.make_results import (
    RESULTS_END_MARKER,
    RESULTS_START_MARKER,
    update_results_files,
)


def _copy_results_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Copy docs/results, README.md, docs/RESULTS.md, and docs/CLAIMS.md into tmp_path."""
    results_dir = tmp_path / "docs" / "results"
    shutil.copytree(Path("docs/results"), results_dir)
    readme = tmp_path / "README.md"
    shutil.copy2(Path("README.md"), readme)
    results_md = tmp_path / "docs" / "RESULTS.md"
    shutil.copy2(Path("docs/RESULTS.md"), results_md)
    claims_md = tmp_path / "docs" / "CLAIMS.md"
    shutil.copy2(Path("docs/CLAIMS.md"), claims_md)
    return results_dir, readme, results_md, claims_md


def test_clean_checkout_exits_zero() -> None:
    """Clean checkout passes all Phase 10D checks with exit code 0."""
    rc = check_results_mod.main([])
    assert rc == 0


def test_changed_readme_digit_makes_check_results_exit_one(tmp_path: Path) -> None:
    """Tampering with a single digit inside the README generated block exits 1."""
    results_dir, readme, results_md, claims_md = _copy_results_workspace(tmp_path)
    text = readme.read_text(encoding="utf-8")
    start = text.index(RESULTS_START_MARKER) + len(RESULTS_START_MARKER)
    end = text.index(RESULTS_END_MARKER)
    block = text[start:end]

    # Flip the first digit inside the bounded results block.
    for i, ch in enumerate(block):
        if ch.isdigit():
            new_digit = "9" if ch != "9" else "8"
            tampered_block = block[:i] + new_digit + block[i + 1 :]
            break
    else:
        raise AssertionError("No digit found inside README results block")

    readme.write_text(text[:start] + tampered_block + text[end:], encoding="utf-8")
    rc = check_results_mod.main(
        [
            "--results-dir",
            str(results_dir),
            "--readme",
            str(readme),
            "--results-md",
            str(results_md),
            "--claims",
            str(claims_md),
        ]
    )
    assert rc == 1

    # Re-running update_results_files restores clean match -> exits 0.
    update_results_files(results_dir=results_dir, docs_results_md=results_md, readme_path=readme)
    rc_fixed = check_results_mod.main(
        [
            "--results-dir",
            str(results_dir),
            "--readme",
            str(readme),
            "--results-md",
            str(results_md),
            "--claims",
            str(claims_md),
        ]
    )
    assert rc_fixed == 0


def test_bumping_schema_version_makes_check_results_exit_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bumping FEATURE_SCHEMA_VERSION invalidates stale docs/results/*.json -> exit 1."""
    results_dir, readme, results_md, claims_md = _copy_results_workspace(tmp_path)
    monkeypatch.setattr(
        check_results_mod, "FEATURE_SCHEMA_VERSION", FEATURE_SCHEMA_VERSION + 1
    )
    rc = check_results_mod.main(
        [
            "--results-dir",
            str(results_dir),
            "--readme",
            str(readme),
            "--results-md",
            str(results_md),
            "--claims",
            str(claims_md),
        ]
    )
    assert rc == 1


def test_missing_claims_json_key_makes_check_results_exit_one(tmp_path: Path) -> None:
    """A CLAIMS.md row pointing at a nonexistent JSON key makes check_results exit 1."""
    results_dir, readme, results_md, claims_md = _copy_results_workspace(tmp_path)
    claims_md.write_text(
        claims_md.read_text(encoding="utf-8")
        + "| broken claim | `docs/results/pooled.json#metrics.does_not_exist.roc_auc` | 0.999 | [0.9, 1.0] | supported |\n",
        encoding="utf-8",
    )
    rc = check_results_mod.main(
        [
            "--results-dir",
            str(results_dir),
            "--readme",
            str(readme),
            "--results-md",
            str(results_md),
            "--claims",
            str(claims_md),
        ]
    )
    assert rc == 1
