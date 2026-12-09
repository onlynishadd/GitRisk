from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import pytest

from backend.ml.evaluate import (
    evaluate_cutoff_ranking,
    evaluate_scores,
    paired_bootstrap_diff,
)
from backend.ml.explain import rank_repo
from backend.ml.train import (
    build_xgb_classifier,
    chronological_split,
    fit_xgb,
    resolve_active_features,
    save_model_artifacts,
    split_integrity_check,
)
from backend.pipeline.dataset import build_dataset, make_cutoffs
from backend.pipeline.ingest import get_commit_date_range
from backend.pipeline.mine import build_commit_table


def _git(repo_path: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_path,
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _commit_at(repo_path: Path, message: str, iso_date: str) -> str:
    env = {
        "GIT_AUTHOR_NAME": "Golden Tester",
        "GIT_AUTHOR_EMAIL": "golden@example.com",
        "GIT_COMMITTER_NAME": "Golden Tester",
        "GIT_COMMITTER_EMAIL": "golden@example.com",
        "GIT_AUTHOR_DATE": iso_date,
        "GIT_COMMITTER_DATE": iso_date,
    }
    return _git(repo_path, "-c", "commit.gpgsign=false", "commit", "-m", message, env=env)


def _risky_source(step: int) -> str:
    lines = [
        f"def parse_payload_{step % 3}(items, mode, threshold, strict=False):",
        "    acc = 0",
        "    for idx, val in enumerate(items):",
        "        if mode == 'alpha' and val > threshold:",
        "            if strict and idx % 2 == 0:",
        "                acc += val * 3",
        "            elif val > 10:",
        "                acc += val + idx",
        "            else:",
        "                acc -= 1",
        "        elif mode == 'beta' or (strict and val < 0):",
        "            for sub in range(3):",
        "                if (val + sub) % 2 == 0:",
        "                    acc += sub",
        "                else:",
        "                    acc -= sub",
        "        else:",
        "            acc += 1 if val == 0 else val",
        "    return acc",
        "",
        "def validate_stream(packets, limit, retries, fallback=None):",
        "    total = 0",
        "    for pos, pkt in enumerate(packets):",
        "        if pkt is None:",
        "            if retries > 0:",
        "                total += retries",
        "                continue",
        "            return -1",
        "        if pkt > limit and (pos % 3 == 0 or retries > 2):",
        "            total += pkt",
        "        elif fallback is not None and pkt < 0:",
        "            total += len(fallback)",
        "        else:",
        "            total += pos",
        f"    return total + {step}",
        "",
    ]
    return "\n".join(lines)


def _build_golden_repo(repo_path: Path) -> Path:
    """Create a deterministic 3-year git repository with risky.py, stable.py, and data_tables.py."""
    repo_path.mkdir(parents=True, exist_ok=True)
    _git(repo_path, "init", "-b", "main")
    _git(repo_path, "config", "user.name", "Golden Tester")
    _git(repo_path, "config", "user.email", "golden@example.com")

    pkg = repo_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "risky.py").write_text(_risky_source(0), encoding="utf-8")
    (pkg / "stable.py").write_text(
        "def clamp(x):\n    return x if x > 0 else 0\n",
        encoding="utf-8",
    )
    (pkg / "helper_a.py").write_text(
        "def double(n):\n    return n * 2\n",
        encoding="utf-8",
    )
    (pkg / "helper_b.py").write_text(
        "def identity(v):\n    return v\n",
        encoding="utf-8",
    )
    (pkg / "helper_c.py").write_text(
        "def negate(n):\n    return -n\n",
        encoding="utf-8",
    )
    # 600 constant assignments, zero functions -> flagged by is_generated_data.
    table_lines = [f"CONST_{i:03d} = {i}" for i in range(600)]
    (pkg / "data_tables.py").write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    t0 = datetime(2021, 1, 15, 12, 0, tzinfo=timezone.utc)
    _git(repo_path, "add", ".")
    _commit_at(repo_path, "Initial project layout", t0.isoformat())

    # Touch helpers once early on (non-bugfix) so they stay small and clean.
    t_early = t0 + timedelta(days=10)
    (pkg / "stable.py").write_text(
        "def clamp(x):\n    return x if x >= 0 else 0\n",
        encoding="utf-8",
    )
    (pkg / "helper_a.py").write_text(
        "def double(n):\n    return n + n\n",
        encoding="utf-8",
    )
    _git(repo_path, "add", "pkg/stable.py", "pkg/helper_a.py")
    _commit_at(repo_path, "Tidy helper doc comments", t_early.isoformat())

    # Edit risky.py roughly every month for ~3 years with bug-fix commits.
    for month_idx in range(1, 38):
        dt = t0 + timedelta(days=month_idx * 30)
        (pkg / "risky.py").write_text(_risky_source(month_idx), encoding="utf-8")
        _git(repo_path, "add", "pkg/risky.py")
        msg = (
            f"Fix crash in risky parser #{month_idx}"
            if month_idx % 2 == 1
            else f"Refactor stream parser batch {month_idx}"
        )
        _commit_at(repo_path, msg, dt.isoformat())

    return repo_path


def test_golden_end_to_end_pipeline(tmp_path: Path) -> None:
    """Run mine -> dataset -> train -> rank on a deterministic 3-year repo under 90 s."""
    started = time.monotonic()

    repo_path = _build_golden_repo(tmp_path / "golden_repo")
    cache_dir_1 = tmp_path / "cache1"
    cache_dir_2 = tmp_path / "cache2"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    commits_df = build_commit_table(repo_path=repo_path, cache_dir=cache_dir_1)
    assert not commits_df.empty
    assert "pkg/risky.py" in set(commits_df["file_path"])

    first_date, last_date = get_commit_date_range(repo_path)
    cutoffs = make_cutoffs(
        first_date=first_date,
        last_date=last_date,
        lookback_days=180,
        window_days=90,
        step_days=90,
    )
    assert len(cutoffs) >= 8

    df1 = build_dataset(
        repo_path=repo_path,
        cutoffs=cutoffs,
        lookback_days=180,
        window_days=90,
        cache_dir=cache_dir_1,
    )
    df2 = build_dataset(
        repo_path=repo_path,
        cutoffs=cutoffs,
        lookback_days=180,
        window_days=90,
        cache_dir=cache_dir_2,
    )

    # Exact dataset determinism across two independent runs.
    pd.testing.assert_frame_equal(df1, df2)
    assert "pkg/data_tables.py" not in set(df1["file_path"])
    assert "pkg/risky.py" in set(df1["file_path"])
    assert "pkg/stable.py" in set(df1["file_path"])

    active_features = resolve_active_features("file_age_days")
    train_df, test_df = chronological_split(
        df1,
        n_test_cutoffs=3,
        window_days=90,
    )
    split_res = split_integrity_check(
        train_df,
        test_df,
        lambda: build_xgb_classifier(
            train_df,
            variant="xgboost_small",
            feature_names=active_features,
        ),
        active_features,
        n_seeds=20,
    )
    assert split_res["status"] == "PASS"

    model = fit_xgb(df1, variant="xgboost_small", feature_names=active_features)
    save_model_artifacts(
        model=model,
        df=df1,
        holdout_df=pd.DataFrame(),
        wf_summary=pd.DataFrame(),
        wf_support={},
        model_dir=models_dir,
        name="golden",
        model_variant="xgboost_small",
        feature_names=active_features,
    )

    ranked = rank_repo(
        repo_path=repo_path,
        name="golden",
        cutoff=last_date + timedelta(seconds=1),
        top_n=20,
        models_dir=models_dir,
        reports_dir=reports_dir,
    )
    assert len(ranked) >= 2
    assert ranked[0]["file_path"] == "pkg/risky.py"
    assert "pkg/data_tables.py" not in {item["file_path"] for item in ranked}

    elapsed = time.monotonic() - started
    assert elapsed < 90.0, f"Golden pipeline took too long: {elapsed:.2f}s"


def test_metrics_fixture_matches_golden_values() -> None:
    """Verify evaluation metrics on tests/fixtures/metrics_fixture.csv within 1e-6."""
    fixture_path = Path("tests/fixtures/metrics_fixture.csv")
    df = pd.read_csv(fixture_path)
    assert len(df) == 300

    model_rocs: dict[str, float] = {}
    base_rocs: dict[str, float] = {}
    model_prs: list[float] = []
    p3_vals: list[float] = []
    p5_vals: list[float] = []
    r20_vals: list[float] = []

    for cutoff, grp in df.groupby("cutoff", sort=True):
        em = evaluate_scores(
            grp["label"].to_numpy(),
            grp["score_model"].to_numpy(),
            frac=0.10,
            warn_single_class=False,
        )
        eb = evaluate_scores(
            grp["label"].to_numpy(),
            grp["score_baseline"].to_numpy(),
            frac=0.10,
            warn_single_class=False,
        )
        rk = evaluate_cutoff_ranking(grp, "score_model")
        model_rocs[str(cutoff)] = em["roc_auc"]
        base_rocs[str(cutoff)] = eb["roc_auc"]
        model_prs.append(em["pr_auc"])
        p3_vals.append(rk["precision_at_3"])
        p5_vals.append(rk["precision_at_5"])
        r20_vals.append(rk["recall_at_20_loc"])

    pooled = evaluate_scores(df["label"].to_numpy(), df["score_model"].to_numpy(), frac=0.10)
    paired = paired_bootstrap_diff(model_rocs, base_rocs, n_boot=500, seed=0)

    tol = 1e-6
    assert float(np.mean(list(model_rocs.values()))) == pytest.approx(0.9648643812246753, abs=tol)
    assert float(np.mean(model_prs)) == pytest.approx(0.9154323888795707, abs=tol)
    assert float(np.mean(p3_vals)) == pytest.approx(0.9444444444444443, abs=tol)
    assert float(np.mean(p5_vals)) == pytest.approx(0.9333333333333332, abs=tol)
    assert float(np.mean(r20_vals)) == pytest.approx(0.3895142031171443, abs=tol)

    assert pooled["roc_auc"] == pytest.approx(0.9655029952489155, abs=tol)
    assert pooled["pr_auc"] == pytest.approx(0.9123657463995007, abs=tol)
    assert pooled["precision_at_10"] == pytest.approx(0.9666666666666667, abs=tol)
    assert pooled["recall_at_10"] == pytest.approx(0.30851063829787234, abs=tol)
    assert pooled["lift_at_10"] == pytest.approx(3.085106382978723, abs=tol)

    assert paired["mean_diff"] == pytest.approx(0.2836006392807863, abs=tol)
    assert paired["ci_low"] == pytest.approx(0.23987545159695897, abs=tol)
    assert paired["ci_high"] == pytest.approx(0.32877241916304417, abs=tol)
    assert paired["excludes_zero"] is True
