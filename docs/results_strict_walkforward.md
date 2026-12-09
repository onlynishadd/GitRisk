# CodeRisk AI Phase 10B-2 — Exploratory Strict-Label Walk-Forward Evaluation

- **Dataset:** `data\features\pooled_dataset.csv`
- **Gate:** `strict_positives >= 30` and `valid_cutoffs >= 8` (per-repo walk-forward)
- **OK repos (5):** click, flask, jinja, requests, scrapy

## Repository Walk-Forward Sufficiency (`label_strict`)

```text
    repo first_strict_cutoff last_strict_cutoff  test_cutoffs  valid_cutoffs  strict_positives       status
   click          2015-01-19         2026-05-21            40             15                41           ok
   flask          2010-10-03         2022-10-30            57             21                66           ok
   httpx          2019-10-01         2023-03-14            21              1                 1 insufficient
   jinja          2007-08-25         2021-06-12            64             26                74           ok
requests          2011-08-12         2023-12-07            54             17                34           ok
    rich          2023-04-23         2025-10-09            18              5                 6 insufficient
  scrapy          2009-10-31         2026-05-05            61             28               111           ok
```

## Condition A: Train on `label_strict`, Test on `label_strict`

### Macro Average (`status=ok`, n=5; 95% cutoff-cluster bootstrap CI)

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%
      xgboost_small 0.674 [0.624, 0.726] 0.130 [0.095, 0.179] 0.217 [0.177, 0.256] 2.548 [1.911, 3.232]
logistic_regression 0.675 [0.628, 0.725] 0.119 [0.091, 0.164] 0.185 [0.152, 0.223] 2.394 [1.818, 3.017]
          nloc_only 0.728 [0.702, 0.757] 0.094 [0.072, 0.125] 0.222 [0.185, 0.261] 3.338 [2.680, 4.075]
         churn_only 0.691 [0.651, 0.730] 0.087 [0.065, 0.128] 0.212 [0.171, 0.256] 2.533 [1.881, 3.252]
             random 0.476 [0.442, 0.511] 0.037 [0.030, 0.056] 0.079 [0.055, 0.104] 0.776 [0.418, 1.261]
```

### Paired Per-Cutoff ROC-AUC Comparisons (2000 bootstraps, seed 0)

- `xgboost_small vs nloc_only: mean diff -0.089, 95% CI [-0.129, -0.050] -> model worse | excludes 0? yes (n=107)`
- `logistic_regression vs nloc_only: mean diff -0.141, 95% CI [-0.191, -0.099] -> model worse | excludes 0? yes (n=107)`

### Walk-Forward Repo: `click`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.588 [0.470, 0.731] 0.103 [0.059, 0.183] 0.253 [0.173, 0.333] 1.572 [0.561, 2.681]            40             15              41     ok
logistic_regression 0.559 [0.419, 0.703] 0.124 [0.056, 0.229] 0.200 [0.120, 0.307] 1.402 [0.491, 2.673]            40             15              41     ok
          nloc_only 0.705 [0.604, 0.811] 0.210 [0.107, 0.329] 0.307 [0.213, 0.413] 4.229 [2.625, 5.892]            40             15              41     ok
         churn_only 0.613 [0.475, 0.750] 0.115 [0.051, 0.244] 0.280 [0.160, 0.427] 1.997 [0.656, 3.521]            40             15              41     ok
             random 0.409 [0.311, 0.486] 0.056 [0.029, 0.110] 0.080 [0.027, 0.147] 0.372 [0.000, 0.844]            40             15              41     ok
```

### Walk-Forward Repo: `flask`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.676 [0.506, 0.816] 0.157 [0.078, 0.289] 0.286 [0.171, 0.400] 2.823 [1.444, 4.345]            57             21              66     ok
logistic_regression 0.683 [0.541, 0.825] 0.148 [0.086, 0.244] 0.238 [0.143, 0.343] 2.551 [1.421, 3.773]            57             21              66     ok
          nloc_only 0.778 [0.730, 0.824] 0.115 [0.066, 0.188] 0.295 [0.190, 0.400] 3.746 [2.230, 5.438]            57             21              66     ok
         churn_only 0.706 [0.623, 0.787] 0.086 [0.047, 0.144] 0.305 [0.190, 0.410] 3.720 [2.132, 5.404]            57             21              66     ok
             random 0.515 [0.421, 0.605] 0.043 [0.024, 0.074] 0.076 [0.038, 0.124] 0.619 [0.171, 1.187]            57             21              66     ok
```

### Walk-Forward Repo: `jinja`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.597 [0.494, 0.712] 0.068 [0.037, 0.131] 0.169 [0.100, 0.262] 3.568 [1.969, 5.102]            64             26              74     ok
logistic_regression 0.590 [0.494, 0.713] 0.052 [0.034, 0.078] 0.162 [0.108, 0.215] 3.425 [1.931, 4.944]            64             26              74     ok
          nloc_only 0.701 [0.655, 0.753] 0.055 [0.034, 0.088] 0.154 [0.092, 0.231] 1.692 [0.725, 2.822]            64             26              74     ok
         churn_only 0.677 [0.601, 0.744] 0.067 [0.037, 0.123] 0.162 [0.100, 0.231] 2.979 [1.625, 4.433]            64             26              74     ok
             random 0.488 [0.423, 0.554] 0.031 [0.020, 0.048] 0.085 [0.046, 0.131] 0.922 [0.217, 1.819]            64             26              74     ok
```

### Walk-Forward Repo: `requests`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.845 [0.747, 0.904] 0.293 [0.134, 0.445] 0.282 [0.188, 0.388] 2.339 [0.663, 4.181]            54             17              34     ok
logistic_regression 0.860 [0.779, 0.914] 0.250 [0.142, 0.393] 0.271 [0.188, 0.376] 2.006 [0.580, 3.889]            54             17              34     ok
          nloc_only 0.751 [0.709, 0.804] 0.074 [0.041, 0.117] 0.318 [0.224, 0.424] 2.790 [1.059, 5.144]            54             17              34     ok
         churn_only 0.785 [0.696, 0.845] 0.149 [0.057, 0.268] 0.235 [0.129, 0.353] 1.084 [0.127, 2.465]            54             17              34     ok
             random 0.483 [0.396, 0.585] 0.044 [0.022, 0.109] 0.118 [0.047, 0.200] 1.045 [0.000, 2.855]            54             17              34     ok
```

### Walk-Forward Repo: `scrapy`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.664 [0.608, 0.716] 0.029 [0.016, 0.055] 0.093 [0.050, 0.136] 2.438 [1.522, 3.592]            61             28             111     ok
logistic_regression 0.682 [0.630, 0.734] 0.021 [0.013, 0.033] 0.057 [0.021, 0.100] 2.586 [1.697, 3.700]            61             28             111     ok
          nloc_only 0.706 [0.662, 0.749] 0.017 [0.011, 0.025] 0.036 [0.007, 0.064] 4.230 [2.821, 5.495]            61             28             111     ok
         churn_only 0.675 [0.612, 0.742] 0.019 [0.011, 0.030] 0.079 [0.043, 0.121] 2.883 [1.526, 4.430]            61             28             111     ok
             random 0.484 [0.422, 0.541] 0.014 [0.007, 0.035] 0.036 [0.007, 0.071] 0.922 [0.288, 1.708]            61             28             111     ok
```

## Condition B: Train on broad `label`, Test on `label_strict`

### Macro Average (`status=ok`, n=5; 95% cutoff-cluster bootstrap CI)

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%
      xgboost_small 0.734 [0.699, 0.769] 0.138 [0.104, 0.184] 0.236 [0.200, 0.275] 2.839 [2.196, 3.555]
logistic_regression 0.712 [0.677, 0.747] 0.130 [0.098, 0.183] 0.201 [0.161, 0.244] 2.536 [2.024, 3.089]
          nloc_only 0.728 [0.702, 0.757] 0.094 [0.072, 0.125] 0.222 [0.185, 0.261] 3.338 [2.680, 4.075]
         churn_only 0.691 [0.651, 0.730] 0.087 [0.065, 0.128] 0.212 [0.171, 0.256] 2.533 [1.881, 3.252]
             random 0.476 [0.442, 0.511] 0.037 [0.030, 0.056] 0.079 [0.055, 0.104] 0.776 [0.418, 1.261]
```

### Paired Per-Cutoff ROC-AUC Comparisons (2000 bootstraps, seed 0)

- `xgboost_small vs nloc_only: mean diff -0.026, 95% CI [-0.050, -0.002] -> model worse | excludes 0? yes (n=107)`
- `logistic_regression vs nloc_only: mean diff -0.076, 95% CI [-0.112, -0.043] -> model worse | excludes 0? yes (n=107)`

### Walk-Forward Repo: `click`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.695 [0.577, 0.802] 0.144 [0.067, 0.275] 0.333 [0.213, 0.453] 2.954 [1.462, 4.666]            40             15              41     ok
logistic_regression 0.584 [0.435, 0.712] 0.109 [0.040, 0.221] 0.213 [0.107, 0.347] 0.735 [0.227, 1.328]            40             15              41     ok
          nloc_only 0.705 [0.604, 0.811] 0.210 [0.107, 0.329] 0.307 [0.213, 0.413] 4.229 [2.625, 5.892]            40             15              41     ok
         churn_only 0.613 [0.475, 0.750] 0.115 [0.051, 0.244] 0.280 [0.160, 0.427] 1.997 [0.656, 3.521]            40             15              41     ok
             random 0.409 [0.311, 0.486] 0.056 [0.029, 0.110] 0.080 [0.027, 0.147] 0.372 [0.000, 0.844]            40             15              41     ok
```

### Walk-Forward Repo: `flask`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.720 [0.628, 0.811] 0.157 [0.094, 0.240] 0.276 [0.181, 0.371] 3.525 [2.042, 5.127]            57             21              66     ok
logistic_regression 0.740 [0.691, 0.798] 0.179 [0.086, 0.296] 0.276 [0.162, 0.400] 3.545 [1.982, 5.292]            57             21              66     ok
          nloc_only 0.778 [0.730, 0.824] 0.115 [0.066, 0.188] 0.295 [0.190, 0.400] 3.746 [2.230, 5.438]            57             21              66     ok
         churn_only 0.706 [0.623, 0.787] 0.086 [0.047, 0.144] 0.305 [0.190, 0.410] 3.720 [2.132, 5.404]            57             21              66     ok
             random 0.515 [0.421, 0.605] 0.043 [0.024, 0.074] 0.076 [0.038, 0.124] 0.619 [0.171, 1.187]            57             21              66     ok
```

### Walk-Forward Repo: `jinja`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.687 [0.623, 0.752] 0.116 [0.036, 0.252] 0.169 [0.108, 0.238] 2.096 [0.918, 3.536]            64             26              74     ok
logistic_regression 0.689 [0.621, 0.756] 0.093 [0.037, 0.212] 0.177 [0.115, 0.246] 2.591 [1.491, 3.747]            64             26              74     ok
          nloc_only 0.701 [0.655, 0.753] 0.055 [0.034, 0.088] 0.154 [0.092, 0.231] 1.692 [0.725, 2.822]            64             26              74     ok
         churn_only 0.677 [0.601, 0.744] 0.067 [0.037, 0.123] 0.162 [0.100, 0.231] 2.979 [1.625, 4.433]            64             26              74     ok
             random 0.488 [0.423, 0.554] 0.031 [0.020, 0.048] 0.085 [0.046, 0.131] 0.922 [0.217, 1.819]            64             26              74     ok
```

### Walk-Forward Repo: `requests`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.859 [0.790, 0.904] 0.244 [0.143, 0.367] 0.318 [0.235, 0.424] 2.496 [0.917, 4.449]            54             17              34     ok
logistic_regression 0.867 [0.812, 0.906] 0.249 [0.129, 0.403] 0.282 [0.188, 0.388] 2.535 [1.172, 4.126]            54             17              34     ok
          nloc_only 0.751 [0.709, 0.804] 0.074 [0.041, 0.117] 0.318 [0.224, 0.424] 2.790 [1.059, 5.144]            54             17              34     ok
         churn_only 0.785 [0.696, 0.845] 0.149 [0.057, 0.268] 0.235 [0.129, 0.353] 1.084 [0.127, 2.465]            54             17              34     ok
             random 0.483 [0.396, 0.585] 0.044 [0.022, 0.109] 0.118 [0.047, 0.200] 1.045 [0.000, 2.855]            54             17              34     ok
```

### Walk-Forward Repo: `scrapy`

```text
              model              ROC-AUC               PR-AUC                  P@5             lift@10%  test_cutoffs  valid_cutoffs  test_positives status
      xgboost_small 0.709 [0.659, 0.758] 0.028 [0.016, 0.053] 0.086 [0.043, 0.129] 3.124 [2.073, 4.281]            61             28             111     ok
logistic_regression 0.682 [0.627, 0.733] 0.019 [0.012, 0.033] 0.057 [0.021, 0.093] 3.276 [2.353, 4.375]            61             28             111     ok
          nloc_only 0.706 [0.662, 0.749] 0.017 [0.011, 0.025] 0.036 [0.007, 0.064] 4.230 [2.821, 5.495]            61             28             111     ok
         churn_only 0.675 [0.612, 0.742] 0.019 [0.011, 0.030] 0.079 [0.043, 0.121] 2.883 [1.526, 4.430]            61             28             111     ok
             random 0.484 [0.422, 0.541] 0.014 [0.007, 0.035] 0.036 [0.007, 0.071] 0.922 [0.288, 1.708]            61             28             111     ok
```
