# CodeRisk AI Phase 10B — Strict Issue-Linked Label Re-Test

- **Dataset:** `data\features\pooled_dataset.csv`
- **OK repos (`valid_cutoffs >= 8` and `strict_positives >= 30`):** none

## Repository Sufficiency Under Strict Labels (`label_strict`)

```text
    repo  cutoffs  test_cutoffs  valid_cutoffs  test_positives       status
   click       48            19              4              18 insufficient
   flask       65            26              2               2 insufficient
   httpx       29            11              0               0 insufficient
   jinja       72            28              5               7 insufficient
requests       62            24              3               3 insufficient
    rich       26            10              2               3 insufficient
  scrapy       69            27              7               9 insufficient
```

## Condition A: Train on `label_strict`, Test on `label_strict`

### Macro Average (`status=ok`, n=0)

```text
              model  macro_roc_auc  macro_roc_auc_ci_low  macro_roc_auc_ci_high  macro_pr_auc  macro_pr_auc_ci_low  macro_pr_auc_ci_high  macro_P@5  macro_P@5_ci_low  macro_P@5_ci_high  macro_lift@10%  macro_lift@10%_ci_low  macro_lift@10%_ci_high
      xgboost_small            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
logistic_regression            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
          nloc_only            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
         churn_only            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
      churn_density            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
             random            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
```

### Paired Per-Cutoff ROC-AUC Comparisons (2000 bootstraps)

- `xgboost_small vs nloc_only: insufficient (n=0) | direction: not significant | excludes 0? no`
- `logistic_regression vs nloc_only: insufficient (n=0) | direction: not significant | excludes 0? no`

## Condition B: Train on broad `label`, Test on `label_strict`

### Macro Average (`status=ok`, n=0)

```text
              model  macro_roc_auc  macro_roc_auc_ci_low  macro_roc_auc_ci_high  macro_pr_auc  macro_pr_auc_ci_low  macro_pr_auc_ci_high  macro_P@5  macro_P@5_ci_low  macro_P@5_ci_high  macro_lift@10%  macro_lift@10%_ci_low  macro_lift@10%_ci_high
      xgboost_small            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
logistic_regression            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
          nloc_only            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
         churn_only            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
      churn_density            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
             random            NaN                   NaN                    NaN           NaN                  NaN                   NaN        NaN               NaN                NaN             NaN                    NaN                     NaN
```

### Paired Per-Cutoff ROC-AUC Comparisons (2000 bootstraps)

- `xgboost_small vs nloc_only: insufficient (n=0) | direction: not significant | excludes 0? no`
- `logistic_regression vs nloc_only: insufficient (n=0) | direction: not significant | excludes 0? no`
