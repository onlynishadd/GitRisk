from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.ml.report_schema import direction_label

RESULTS_START_MARKER = "<!-- RESULTS:START -->"
RESULTS_END_MARKER = "<!-- RESULTS:END -->"


def _is_num(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt3(val: Any) -> str:
    return f"{float(val):.3f}" if _is_num(val) else "nan"


def _fmt_signed3(val: Any) -> str:
    return f"{float(val):+.3f}" if _is_num(val) else "nan"


def _fmt_ci(val: Any, lo: Any, hi: Any) -> str:
    if not _is_num(val):
        return "nan"
    if _is_num(lo) and _is_num(hi):
        return f"{float(val):.3f} [{float(lo):.3f}, {float(hi):.3f}]"
    return f"{float(val):.3f}"


def _fmt_signed_ci(val: Any, lo: Any, hi: Any) -> str:
    if not _is_num(val):
        return "nan"
    if _is_num(lo) and _is_num(hi):
        return f"{float(val):+.3f} [{float(lo):+.3f}, {float(hi):+.3f}]"
    return f"{float(val):+.3f}"


def _load_results_jsons(results_dir: Path) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    for p in sorted(results_dir.glob("*.json")):
        data[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return data


def _comparison_direction(comp: dict[str, Any]) -> str:
    if comp.get("direction"):
        return str(comp["direction"])
    return direction_label(comp.get("ci_low"), comp.get("ci_high"))


def _format_comparisons_table(comparisons: Sequence[dict[str, Any]]) -> list[str]:
    if not comparisons:
        return ["_No comparisons recorded._"]
    lines = [
        "| Comparison | Mean Diff | 95% CI | Direction |",
        "| --- | ---: | --- | --- |",
    ]
    for c in comparisons:
        md = _fmt_signed3(c.get("mean_diff"))
        lo = c.get("ci_low")
        hi = c.get("ci_high")
        ci_str = f"[{float(lo):+.3f}, {float(hi):+.3f}]" if _is_num(lo) and _is_num(hi) else "[nan, nan]"
        lines.append(f"| `{c.get('name', '')}` | {md} | {ci_str} | **{_comparison_direction(c)}** |")
    return lines


def _format_sanity_summary(sanity: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    null_c = sanity.get("null_check") or {}
    if null_c:
        if "real_auc" in null_c:
            lines.append(
                f"- **Null check:** real ROC-AUC `{_fmt3(null_c.get('real_auc'))}`, "
                f"shuffled mean `{_fmt3(null_c.get('mean'))}` (sd `{_fmt3(null_c.get('sd'))}`, "
                f"p=`{float(null_c.get('p_value', 0.0)):.4f}`) -> `{null_c.get('status', '')}`"
            )
        elif "mean_auc" in null_c:
            lines.append(
                f"- **Shuffled outcome check:** mean ROC-AUC `{_fmt3(null_c.get('mean_auc'))}` "
                f"(sd `{_fmt3(null_c.get('sd_auc'))}`, seeds=`{null_c.get('n_seeds', 0)}`) -> `{null_c.get('status', '')}`"
            )
    split_c = sanity.get("split_integrity") or {}
    if split_c and "mean" in split_c:
        lines.append(
            f"- **Split integrity check:** mean ROC-AUC `{_fmt3(split_c.get('mean'))}` "
            f"(sd `{_fmt3(split_c.get('sd'))}`, max `{_fmt3(split_c.get('max'))}`) -> `{split_c.get('status', '')}`"
        )
    return lines


def build_docs_results_md(results_dir: Path = Path("docs/results")) -> str:
    """Build complete docs/RESULTS.md markdown from docs/results/*.json."""
    jsons = _load_results_jsons(results_dir)
    if not jsons:
        raise FileNotFoundError(f"No JSON files found in {results_dir}")

    sample = next(iter(jsons.values()))
    schema_ver = sample.get("feature_schema_version")
    cfg_hash = sample.get("label_config_hash")

    lines: list[str] = [
        "# CodeRisk AI — Generated Evaluation Results",
        "",
        f"> Generated strictly from `docs/results/*.json` (`feature_schema_version={schema_ver}`, `label_config_hash={cfg_hash}`).",
        "",
    ]

    for key in ("requests", "rich"):
        if key not in jsons:
            continue
        d = jsons[key]
        wf = d["metrics"].get("walk_forward", {})
        lines.extend(
            [
                f"## Per-Repo Walk-Forward: `{key}`",
                "",
                "| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | P@5 (95% CI) | lift@10% (95% CI) |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for m_name, row in wf.items():
            lines.append(
                f"| `{m_name}` | {_fmt_ci(row.get('roc_auc'), row.get('roc_auc_ci_low'), row.get('roc_auc_ci_high'))} | "
                f"{_fmt_ci(row.get('pr_auc'), row.get('pr_auc_ci_low'), row.get('pr_auc_ci_high'))} | "
                f"{_fmt_ci(row.get('precision_at_5'), row.get('precision_at_5_ci_low'), row.get('precision_at_5_ci_high'))} | "
                f"{_fmt_ci(row.get('lift_at_10'), row.get('lift_at_10_ci_low'), row.get('lift_at_10_ci_high'))} |"
            )
        lines.extend(["", *_format_comparisons_table(d.get("comparisons", [])), ""])
        lines.extend([*_format_sanity_summary(d.get("sanity", {})), ""])

    if "pooled" in jsons:
        d = jsons["pooled"]
        macro_ok = d["metrics"].get("macro_ok", {})
        lines.extend(
            [
                "## Leave-One-Repo-Out Pooled Evaluation (Macro Average, `status=ok`)",
                "",
                "| Model | Macro ROC-AUC | Macro PR-AUC | Macro P@5 | Macro lift@10% | Macro recall@20%LOC |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m_name, row in macro_ok.items():
            lines.append(
                f"| `{m_name}` | {_fmt3(row.get('macro_roc_auc'))} | {_fmt3(row.get('macro_pr_auc'))} | "
                f"{_fmt3(row.get('macro_P@5'))} | {_fmt3(row.get('macro_lift@10%'))} | {_fmt3(row.get('macro_recall@20%LOC'))} |"
            )
        lines.extend(["", *_format_comparisons_table(d.get("comparisons", [])), ""])
        lines.extend([*_format_sanity_summary(d.get("sanity", {})), ""])

    for s_key, s_title in (
        ("strict", "Phase 10B — Strict Issue-Linked Labels (Held-Out Tail)"),
        ("strict_walkforward", "Phase 10B-2 — Exploratory Strict-Label Walk-Forward"),
    ):
        if s_key not in jsons:
            continue
        d = jsons[s_key]
        lines.extend([f"## {s_title}", ""])
        lines.append("| Repo | Cutoffs | Test Cutoffs | Valid Cutoffs | Positives | Status |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for r in d.get("repos", []):
            lines.append(
                f"| `{r['name']}` | {r.get('cutoffs', '')} | {r.get('test_cutoffs', '')} | "
                f"{r.get('valid_cutoffs', '')} | {r.get('positives', '')} | {r.get('status', '')} |"
            )
        lines.append("")
        for cond_key in ("A_strict_to_strict", "B_broad_to_strict"):
            cond = d.get("metrics", {}).get(cond_key, {}).get("macro", {})
            if not cond:
                continue
            lines.extend(
                [
                    f"### `{cond_key}`",
                    "",
                    "| Model | Macro ROC-AUC | Macro PR-AUC | Macro P@5 | Macro lift@10% |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for m_name, row in cond.items():
                lines.append(
                    f"| `{m_name}` | {_fmt_ci(row.get('macro_roc_auc'), row.get('macro_roc_auc_ci_low'), row.get('macro_roc_auc_ci_high'))} | "
                    f"{_fmt_ci(row.get('macro_pr_auc'), row.get('macro_pr_auc_ci_low'), row.get('macro_pr_auc_ci_high'))} | "
                    f"{_fmt_ci(row.get('macro_P@5'), row.get('macro_P@5_ci_low'), row.get('macro_P@5_ci_high'))} | "
                    f"{_fmt_ci(row.get('macro_lift@10%'), row.get('macro_lift@10%_ci_low'), row.get('macro_lift@10%_ci_high'))} |"
                )
            lines.append("")
        lines.extend([*_format_comparisons_table(d.get("comparisons", [])), ""])

    if "pr_backtest_v2" in jsons:
        d = jsons["pr_backtest_v2"]
        pooled_all = d["metrics"].get("pooled_all", {})
        lines.extend(
            [
                "## Phase 10C Amendment A1 — PR Risk & JIT Backtest (v2)",
                "",
                f"- **Outcome:** {d.get('outcome_definition', 'a later bug-fix commit touches one of the same files within 90 days')}",
                f"- **Shipped Scorer:** `{d.get('shipped_scorer')}` | **Status:** `{d.get('shipped_status')}`",
                "",
                "| Scorer | ROC-AUC (95% CI) | PR-AUC (95% CI) | P@20% (95% CI) | lift@20% (95% CI) |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for s_name, row in pooled_all.items():
            lines.append(
                f"| `{s_name}` | {_fmt_ci(row.get('roc_auc'), row.get('roc_auc_ci_low'), row.get('roc_auc_ci_high'))} | "
                f"{_fmt_ci(row.get('pr_auc'), row.get('pr_auc_ci_low'), row.get('pr_auc_ci_high'))} | "
                f"{_fmt_ci(row.get('precision_at_20'), row.get('precision_at_20_ci_low'), row.get('precision_at_20_ci_high'))} | "
                f"{_fmt_ci(row.get('lift_at_20'), row.get('lift_at_20_ci_low'), row.get('lift_at_20_ci_high'))} |"
            )
        jit_comps = [c for c in d.get("comparisons", []) if c.get("scorer") == d.get("shipped_scorer")]
        lines.extend(["", *_format_comparisons_table(jit_comps), ""])

        lvl = d["metrics"].get("level_analysis", {}).get("pooled", {})
        if lvl:
            rates = lvl.get("rates", {})
            hl = lvl.get("high_low_ratio", {})
            lines.extend(
                [
                    "### Heuristic Percentile Level Rates (`High >= 90th`, `Medium >= 70th`, `Low < 70th`)",
                    "",
                    "| Band | Count | Outcome Rate (95% CI) |",
                    "| --- | ---: | --- |",
                    f"| High | {lvl.get('counts', {}).get('High', 0)} | {_fmt_ci(rates.get('High', {}).get('rate'), rates.get('High', {}).get('ci_low'), rates.get('High', {}).get('ci_high'))} |",
                    f"| Medium | {lvl.get('counts', {}).get('Medium', 0)} | {_fmt_ci(rates.get('Medium', {}).get('rate'), rates.get('Medium', {}).get('ci_low'), rates.get('Medium', {}).get('ci_high'))} |",
                    f"| Low | {lvl.get('counts', {}).get('Low', 0)} | {_fmt_ci(rates.get('Low', {}).get('rate'), rates.get('Low', {}).get('ci_low'), rates.get('Low', {}).get('ci_high'))} |",
                    f"| **High / Low ratio** | — | **{_fmt_ci(hl.get('ratio'), hl.get('ci_low'), hl.get('ci_high'))}** |",
                    "",
                ]
            )

    if "mining" in jsons:
        d = jsons["mining"]
        per_repo = d["metrics"].get("per_repo", {})
        lines.extend(
            [
                "## Dataset Mining & Feature Build Timings (Cached Schema Run)",
                "",
                "| Repo | Rows | Cutoffs | Positives | Build Time (s) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for repo_name, row in per_repo.items():
            lines.append(
                f"| `{repo_name}` | {row.get('rows', 0)} | {row.get('cutoffs', 0)} | "
                f"{row.get('positives', 0)} | {_fmt3(row.get('elapsed_s'))} |"
            )
        lines.extend(
            [
                "",
                f"- **Max per-repo time:** `{_fmt3(d['metrics'].get('max_elapsed_s'))} s` | "
                f"**Mean:** `{_fmt3(d['metrics'].get('mean_elapsed_s'))} s` | "
                f"**Total (7 repos):** `{_fmt3(d['metrics'].get('total_elapsed_s'))} s`",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def build_readme_results_block(results_dir: Path = Path("docs/results")) -> str:
    """Render the bounded summary block placed between RESULTS:START and RESULTS:END in README.md."""
    jsons = _load_results_jsons(results_dir)
    if not jsons:
        raise FileNotFoundError(f"No JSON files found in {results_dir}")

    sample = next(iter(jsons.values()))
    schema_ver = sample.get("feature_schema_version")
    cfg_hash = sample.get("label_config_hash")

    lines: list[str] = [
        f"_Schema v{schema_ver} (`label_config_hash={cfg_hash}`) — all metrics rounded to 3 decimals._",
        "",
        "### File-Level & Cross-Repo Defect Models",
        "",
        "| Study / Model | Metric | Value (95% CI) | Comparison vs Baseline | Diff (95% CI) | Direction |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    def _find_cmp(doc: dict[str, Any], name: str) -> dict[str, Any] | None:
        return next((c for c in doc.get("comparisons", []) if c.get("name") == name), None)

    for key in ("requests", "rich"):
        if key in jsons:
            d = jsons[key]
            row = d["metrics"].get("walk_forward", {}).get("xgboost_mono", {})
            c_nloc = _find_cmp(d, "xgboost_mono vs nloc_only")
            c_rand = _find_cmp(d, "xgboost_mono vs random")
            if c_nloc:
                lines.append(
                    f"| `{key}` (`xgboost_mono`) | ROC-AUC | "
                    f"{_fmt_ci(row.get('roc_auc'), row.get('roc_auc_ci_low'), row.get('roc_auc_ci_high'))} | "
                    f"`xgboost_mono vs nloc_only` | {_fmt_signed_ci(c_nloc.get('mean_diff'), c_nloc.get('ci_low'), c_nloc.get('ci_high'))} | "
                    f"**{_comparison_direction(c_nloc)}** |"
                )
            if c_rand:
                lines.append(
                    f"| `{key}` (`xgboost_mono`) | ROC-AUC | "
                    f"{_fmt_ci(row.get('roc_auc'), row.get('roc_auc_ci_low'), row.get('roc_auc_ci_high'))} | "
                    f"`xgboost_mono vs random` | {_fmt_signed_ci(c_rand.get('mean_diff'), c_rand.get('ci_low'), c_rand.get('ci_high'))} | "
                    f"**{_comparison_direction(c_rand)}** |"
                )

    if "pooled" in jsons:
        d = jsons["pooled"]
        macro = d["metrics"].get("macro_ok", {})
        for cmp_name, model_key in (
            ("per_repo_xgboost_small vs random", "per_repo_xgboost_small"),
            ("per_repo_xgboost_small vs nloc_only", "per_repo_xgboost_small"),
            ("pooled xgboost vs nloc_only", "pooled_xgboost"),
            ("pooled logistic vs nloc_only", "pooled_logistic"),
            ("pooled xgboost vs per-repo xgboost", "pooled_xgboost"),
        ):
            c = _find_cmp(d, cmp_name)
            m_row = macro.get(model_key, {})
            if c:
                lines.append(
                    f"| `pooled` (`{model_key}`) | Macro ROC-AUC | {_fmt3(m_row.get('macro_roc_auc'))} | "
                    f"`{cmp_name}` | {_fmt_signed_ci(c.get('mean_diff'), c.get('ci_low'), c.get('ci_high'))} | "
                    f"**{_comparison_direction(c)}** |"
                )

    if "strict" in jsons:
        d = jsons["strict"]
        n_ok = len(d.get("ok_repos", []))
        c = _find_cmp(d, "A_strict_to_strict: xgboost_small vs nloc_only")
        lines.append(
            f"| `strict` (10B tail, ok={n_ok}) | ROC-AUC | nan (insufficient) | "
            f"`xgboost_small vs nloc_only` | nan | **{_comparison_direction(c or {})}** |"
        )

    if "strict_walkforward" in jsons:
        d = jsons["strict_walkforward"]
        row = d["metrics"].get("A_strict_to_strict", {}).get("macro", {}).get("xgboost_small", {})
        c = _find_cmp(d, "A_strict_to_strict: xgboost_small vs nloc_only")
        if c:
            lines.append(
                f"| `strict_walkforward` (10B-2 Cond A) | Macro ROC-AUC | "
                f"{_fmt_ci(row.get('macro_roc_auc'), row.get('macro_roc_auc_ci_low'), row.get('macro_roc_auc_ci_high'))} | "
                f"`xgboost_small vs nloc_only` | {_fmt_signed_ci(c.get('mean_diff'), c.get('ci_low'), c.get('ci_high'))} | "
                f"**{_comparison_direction(c)}** |"
            )

    if "pr_backtest_v2" in jsons:
        d = jsons["pr_backtest_v2"]
        shipped = d.get("shipped_scorer", "jit")
        status = d.get("shipped_status", "partially validated")
        unbeaten = ", ".join(d.get("unbeaten_baselines", []))
        s_row = d["metrics"].get("pooled_all", {}).get(shipped, {})
        lvl = d["metrics"].get("level_analysis", {}).get("pooled", {})
        rates = lvl.get("rates", {})
        hl = lvl.get("high_low_ratio", {})

        lines.extend(
            [
                "",
                "### Pull Request / Commit Backtest (`v2`, 7 Repositories)",
                "",
                f"- **Shipped PR scorer:** `{shipped}` | **Status:** `{status}` (did not beat: `{unbeaten}`)",
                f"- **Pooled ROC-AUC / PR-AUC:** `{_fmt_ci(s_row.get('roc_auc'), s_row.get('roc_auc_ci_low'), s_row.get('roc_auc_ci_high'))}` / "
                f"`{_fmt_ci(s_row.get('pr_auc'), s_row.get('pr_auc_ci_low'), s_row.get('pr_auc_ci_high'))}`",
                f"- **Heuristic Percentile Levels (`High >= 90th`, `Low < 70th`):** High rate `{_fmt_ci(rates.get('High', {}).get('rate'), rates.get('High', {}).get('ci_low'), rates.get('High', {}).get('ci_high'))}` vs Low rate `{_fmt_ci(rates.get('Low', {}).get('rate'), rates.get('Low', {}).get('ci_low'), rates.get('Low', {}).get('ci_high'))}` | **High/Low ratio:** `{_fmt_ci(hl.get('ratio'), hl.get('ci_low'), hl.get('ci_high'))}`",
                "",
                "| Baseline Compared (`jit`) | Mean Diff ROC-AUC | 95% CI | Direction |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for c in d.get("comparisons", []):
            if c.get("scorer") != shipped:
                continue
            lo, hi = c.get("ci_low"), c.get("ci_high")
            ci_str = f"[{float(lo):+.3f}, {float(hi):+.3f}]" if _is_num(lo) and _is_num(hi) else "[nan, nan]"
            lines.append(
                f"| `{c.get('baseline')}` | {_fmt_signed3(c.get('mean_diff'))} | {ci_str} | **{_comparison_direction(c)}** |"
            )
        ax_row = d["metrics"].get("pooled_all", {}).get("author_experience", {})
        if ax_row:
            lines.extend(
                [
                    "",
                    f"> Note: `author_experience` alone scores below chance (ROC-AUC `{_fmt_ci(ax_row.get('roc_auc'), ax_row.get('roc_auc_ci_low'), ax_row.get('roc_auc_ci_high'))}`, opposite to the classic direction), so wins against it are not counted as model value.",
                ]
            )

    if "mining" in jsons:
        m = jsons["mining"]["metrics"]
        lines.extend(
            [
                "",
                f"### Dataset Mining Throughput ({len(m.get('per_repo', {}))} Repositories)",
                "",
                f"- **Warm cached rebuild time:** mean `{_fmt3(m.get('mean_elapsed_s'))} s` | max `{_fmt3(m.get('max_elapsed_s'))} s` | total `{_fmt3(m.get('total_elapsed_s'))} s` across `{m.get('total_rows', 0)}` rows.",
            ]
        )

    return "\n".join(lines).strip()


def replace_readme_results_block(readme_text: str, new_block: str) -> str:
    """Replace content strictly between <!-- RESULTS:START --> and <!-- RESULTS:END -->."""
    start_idx = readme_text.find(RESULTS_START_MARKER)
    end_idx = readme_text.find(RESULTS_END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(
            f"README must contain {RESULTS_START_MARKER} followed by {RESULTS_END_MARKER}"
        )
    before = readme_text[: start_idx + len(RESULTS_START_MARKER)]
    after = readme_text[end_idx:]
    return f"{before}\n{new_block}\n{after}"


def extract_readme_results_block(readme_text: str) -> str:
    """Return stripped block currently between <!-- RESULTS:START --> and <!-- RESULTS:END -->."""
    start_idx = readme_text.find(RESULTS_START_MARKER)
    end_idx = readme_text.find(RESULTS_END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(
            f"README must contain {RESULTS_START_MARKER} followed by {RESULTS_END_MARKER}"
        )
    inner = readme_text[start_idx + len(RESULTS_START_MARKER) : end_idx]
    return inner.strip()


def update_results_files(
    results_dir: Path = Path("docs/results"),
    docs_results_md: Path = Path("docs/RESULTS.md"),
    readme_path: Path = Path("README.md"),
) -> tuple[Path, Path]:
    """Generate docs/RESULTS.md and update the bounded results block in README.md."""
    results_md_text = build_docs_results_md(results_dir)
    docs_results_md.parent.mkdir(parents=True, exist_ok=True)
    docs_results_md.write_text(results_md_text, encoding="utf-8")

    readme_block = build_readme_results_block(results_dir)
    current_readme = readme_path.read_text(encoding="utf-8")
    updated_readme = replace_readme_results_block(current_readme, readme_block)
    readme_path.write_text(updated_readme, encoding="utf-8")
    return docs_results_md, readme_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate docs/RESULTS.md and README results block.")
    parser.add_argument("--results-dir", type=Path, default=Path("docs/results"))
    parser.add_argument("--out-md", type=Path, default=Path("docs/RESULTS.md"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    md_p, readme_p = update_results_files(
        results_dir=args.results_dir,
        docs_results_md=args.out_md,
        readme_path=args.readme,
    )
    print(f"Wrote {md_p} and updated {readme_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
