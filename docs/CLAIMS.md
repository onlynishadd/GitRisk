# CodeRisk AI — Claims & Evidence Register

> Every quantitative claim must map to a schema-checked JSON artifact under `docs/results/`. Verified by `python scripts/check_results.py`.
> Allowed `status` values: `supported`, `not significant`, `not tested`.

| claim | evidence file and key | value | interval | status |
| --- | --- | --- | --- | --- |
| beats a random ranking (per-repo `xgboost_small` macro LORO) | `docs/results/pooled.json#comparisons[name=per_repo_xgboost_small vs random].mean_diff` | +0.291 (model better) | [+0.219, +0.362] | supported |
| ties the lines-of-code baseline (macro, per-repo training) | `docs/results/pooled.json#comparisons[name=per_repo_xgboost_small vs nloc_only].mean_diff` | -0.017 (not significant) | [-0.050, +0.014] | not significant |
| pooled cross-repo model does not transfer (`pooled xgboost vs nloc_only`) | `docs/results/pooled.json#comparisons[name=pooled xgboost vs nloc_only].mean_diff` | -0.040 (not significant) | [-0.079, +0.010] | not significant |
| label-permutation null check significant (`requests`) | `docs/results/requests.json#sanity.null_check.real_auc` | 0.730 (p=0.0323, SIGNIFICANT) | null mean 0.430, max 0.591 | supported |
| split integrity passes (30-seed random label shuffles) | `docs/results/pooled.json#sanity.split_integrity.mean` | 0.499 (PASS) | sd 0.054, max 0.629 | supported |
| issue-linked label result (10B held-out tail: insufficient, not tested) | `docs/results/strict.json#comparisons[name=A_strict_to_strict: xgboost_small vs nloc_only].direction` | not significant (n=0 ok repos) | insufficient | not tested |
| issue-linked label result (10B-2 walk-forward Cond A: exploratory, `xgboost_small` vs `nloc_only`) | `docs/results/strict_walkforward.json#comparisons[name=A_strict_to_strict: xgboost_small vs nloc_only].mean_diff` | -0.089 (model worse) | [-0.129, -0.050] | not significant |
| file-level model ties the lines-of-code baseline on broad labels (`requests`) | `docs/results/requests.json#comparisons[name=xgboost_mono vs nloc_only].mean_diff` | -0.005 (not significant) | [-0.033, +0.020] | not significant |
| PR scorer status: `jit` is `partially validated` (beats size, files, max CCN; ties max file NLOC, prior bug fixes, 90d touched churn) | `docs/results/pr_backtest_v2.json#shipped_status` | partially validated (ROC-AUC 0.721) | [0.688, 0.752] | supported |
| High-level PRs are followed by a same-file bug fix within 90 days about twice as often as Low-level PRs | `docs/results/pr_backtest_v2.json#metrics.level_analysis.pooled.high_low_ratio.ratio` | 2.041 (High 0.750 vs Low 0.367) | [1.790, 2.320] | supported |
| level cut-offs (`High >= 90th`, `Medium >= 70th`, `Low < 70th`) are heuristic (never validated) | `docs/results/pr_backtest_v2.json#metrics.level_analysis.cutoffs_heuristic` | true (heuristic, never validated) | N/A | not tested |
| NOT a claim: `author_experience` (below chance, AUC 0.462, opposite to classic finding) — never cite wins against it | `docs/results/pr_backtest_v2.json#metrics.pooled_all.author_experience.roc_auc` | 0.462 (below chance) | [0.429, 0.497] | not significant |
| mining time per repo (cached schema build across 7 repos) | `docs/results/mining.json#metrics.max_elapsed_s` | max 2.469 s (mean 1.466 s) | 0.812 s to 2.469 s | supported |
