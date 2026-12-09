# CodeRisk AI — Claims & Evidence Register

> Every quantitative claim must map to a schema-checked JSON artifact under `docs/results/`. Verified by `python scripts/check_results.py`.
> Allowed `status` values: `supported`, `not significant`, `not tested`.

<a id="claims-table"></a>

| ID | claim | evidence file and key | value | interval | status |
| --- | --- | --- | --- | --- | --- |
| C1 | beats a random ranking (per-repo `xgboost_small` macro LORO, `status=ok`) | `docs/results/pooled.json#comparisons[name=per_repo_xgboost_small vs random].mean_diff` | +0.291 (model better) | [+0.219, +0.362] | supported |
| C2 | ties the lines-of-code baseline (macro, per-repo training, broad keyword labels) | `docs/results/pooled.json#comparisons[name=per_repo_xgboost_small vs nloc_only].mean_diff` | -0.017 (not significant) | [-0.050, +0.014] | not significant |
| C3 | pooled cross-repo model does not beat per-repo or size baselines (`pooled xgboost vs nloc_only`, `status=ok`) | `docs/results/pooled.json#comparisons[name=pooled xgboost vs nloc_only].mean_diff` | -0.040 (not significant) | [-0.079, +0.010] | not significant |
| C4 | label-permutation null check significant (`requests`) | `docs/results/requests.json#sanity.null_check.real_auc` | 0.730 (p=0.0323, SIGNIFICANT) | null mean 0.430, max 0.591 | supported |
| C5 | split integrity passes (30-seed random label shuffles) | `docs/results/pooled.json#sanity.split_integrity.mean` | 0.499 (PASS) | sd 0.054, max 0.629 | supported |
| C6 | issue-linked label result (10B held-out tail: insufficient, not tested) | `docs/results/strict.json#comparisons[name=A_strict_to_strict: xgboost_small vs nloc_only].direction` | not tested (insufficient, n=0 ok repos) | insufficient | not tested |
| C7 | issue-linked label result (10B-2 walk-forward Cond A, exploratory, older history: `xgboost_small` vs `nloc_only`) | `docs/results/strict_walkforward.json#comparisons[name=A_strict_to_strict: xgboost_small vs nloc_only].mean_diff` | -0.089 (model worse) | [-0.129, -0.050] | not significant |
| C8 | file-level product model (`xgboost_small`, no `file_age_days`) ties lines-of-code on broad keyword labels (`requests`) | `docs/results/requests.json#comparisons[name=xgboost_small_no_age vs nloc_only].mean_diff` | -0.012 (not significant) | [-0.035, +0.010] | not significant |
| C9 | PR scorer status: `jit` is `partially validated` (beats size, files, max CCN; ties max file NLOC, prior bug fixes, 90d touched churn) | `docs/results/pr_backtest_v2.json#shipped_status` | partially validated (ROC-AUC 0.721) | [0.688, 0.752] | supported |
| C10 | High-level PRs are followed by a same-file bug fix within 90 days about twice as often as Low-level PRs | `docs/results/pr_backtest_v2.json#metrics.level_analysis.pooled.high_low_ratio.ratio` | 2.041 (High 0.750 vs Low 0.367) | [1.790, 2.320] | supported |
| C11 | level cut-offs (`High >= 90th`, `Medium >= 70th`, `Low < 70th`) and extra-testing rule are heuristic (never validated) | `docs/results/pr_backtest_v2.json#metrics.level_analysis.cutoffs_heuristic` | true (heuristic, never validated) | N/A | not tested |
| C12 | NOT a claim: `author_experience` (below chance, AUC 0.462, opposite to classic finding) — excluded from model comparisons | `docs/results/pr_backtest_v2.json#metrics.pooled_all.author_experience.roc_auc` | 0.462 (below chance) | [0.429, 0.497] | not significant |
| C13 | cold dataset mining time per repo across 7 repos (replacing previous PyDriller pipeline kept behind `--legacy`) | `docs/results/mining.json#metrics.max_cold_build_seconds` | max 255.734 s (mean 78.116 s) | 26.484 s to 255.734 s | supported |
| C14 | pooled model was at chance on `requests` when `file_age_days` was included (permutation check not significant) | `docs/results/pooled.json#sanity.null_check.real_auc` | 0.509 (p=0.0968, NOT SIGNIFICANT) | null mean 0.385, max 0.550 | not significant |
