# CodeRisk AI Pooled Leave-One-Repo-Out Evaluation

- **Dataset:** `data\features\pooled_dataset.csv`
- **Repos (7):** click, flask, httpx, jinja, requests, rich, scrapy
- **OK repos (5):** click, flask, jinja, rich, scrapy | **Insufficient repos (2):** httpx, requests
- **Rows:** 22522 | **Positives:** 2065 (9.17%)
- **Label config hash:** `e91849e8`
- **Git commit:** `unknown`
- **Final feature set decision:** Dropped file_age_days (macro ROC-AUC diff -0.002; loss=0.002, CI excludes 0=False).

## Held-Out Repo Sufficiency Summary

```text
    repo  cutoffs  test_cutoffs  valid_cutoffs  test_positives       status
   click       48             8              7              43           ok
   flask       65            15             11              30           ok
   httpx       29            11              5               8 insufficient
   jinja       72            10              6              33           ok
requests       62            24             13              26 insufficient
    rich       26             9              8              31           ok
  scrapy       69             8              8             131           ok
```

## Macro-Average Summary Across Held-Out Repos (status=ok only, n=5)

```text
                          model  macro_roc_auc  macro_pr_auc  macro_P@5  macro_lift@10%  macro_recall@20%LOC
                         random          0.515         0.164      0.167           0.873                0.174
                     churn_only          0.658         0.243      0.345           2.551                0.154
                      nloc_only          0.752         0.285      0.369           2.750                0.077
                  churn_density          0.615         0.179      0.262           1.601                0.190
              per_repo_logistic          0.716         0.263      0.340           1.927                0.069
       per_repo_logistic_no_age          0.701         0.247      0.328           2.040                0.069
               per_repo_xgboost          0.688         0.249      0.273           2.227                0.155
        per_repo_xgboost_no_age          0.686         0.259      0.312           2.564                0.173
         per_repo_xgboost_small          0.729         0.257      0.337           2.216                0.120
  per_repo_xgboost_small_no_age          0.718         0.251      0.327           2.451                0.157
                pooled_logistic          0.716         0.270      0.361           2.668                0.089
         pooled_logistic_no_age          0.713         0.262      0.345           2.803                0.074
                 pooled_xgboost          0.696         0.276      0.325           2.817                0.145
          pooled_xgboost_no_age          0.694         0.244      0.293           2.334                0.122
           pooled_xgboost_small          0.731         0.275      0.348           3.267                0.085
    pooled_xgboost_small_no_age          0.730         0.268      0.349           2.797                0.058
            pooled_own_logistic          0.716         0.275      0.367           2.643                0.079
     pooled_own_logistic_no_age          0.716         0.269      0.355           2.800                0.073
             pooled_own_xgboost          0.709         0.274      0.351           2.300                0.088
      pooled_own_xgboost_no_age          0.707         0.267      0.319           2.406                0.120
       pooled_own_xgboost_small          0.740         0.281      0.377           2.804                0.097
pooled_own_xgboost_small_no_age          0.731         0.264      0.367           2.746                0.076
```

## Macro-Average Summary Across All Held-Out Repos (including insufficient, n=7)

```text
                          model  macro_roc_auc  macro_pr_auc  macro_P@5  macro_lift@10%  macro_recall@20%LOC
                         random          0.512         0.134      0.145           1.008                0.186
                     churn_only          0.651         0.199      0.287           2.510                0.121
                      nloc_only          0.749         0.242      0.322           2.929                0.066
                  churn_density          0.610         0.146      0.206           1.489                0.207
              per_repo_logistic          0.730         0.236      0.302           2.376                0.085
       per_repo_logistic_no_age          0.710         0.220      0.299           2.443                0.096
               per_repo_xgboost          0.689         0.213      0.242           2.615                0.164
        per_repo_xgboost_no_age          0.677         0.216      0.275           2.348                0.138
         per_repo_xgboost_small          0.727         0.222      0.301           2.805                0.150
  per_repo_xgboost_small_no_age          0.719         0.214      0.286           2.753                0.152
                pooled_logistic          0.726         0.226      0.313           2.339                0.072
         pooled_logistic_no_age          0.724         0.222      0.307           2.535                0.061
                 pooled_xgboost          0.686         0.231      0.279           2.591                0.115
          pooled_xgboost_no_age          0.700         0.224      0.260           2.515                0.094
           pooled_xgboost_small          0.740         0.239      0.314           3.488                0.092
    pooled_xgboost_small_no_age          0.742         0.239      0.323           3.172                0.044
            pooled_own_logistic          0.729         0.231      0.325           2.659                0.064
     pooled_own_logistic_no_age          0.729         0.227      0.310           2.632                0.061
             pooled_own_xgboost          0.705         0.236      0.298           2.241                0.102
      pooled_own_xgboost_no_age          0.730         0.246      0.298           2.614                0.124
       pooled_own_xgboost_small          0.746         0.243      0.335           3.053                0.098
pooled_own_xgboost_small_no_age          0.743         0.237      0.338           3.290                0.097
```

## Overall Paired Per-Cutoff ROC-AUC Comparisons — status=ok only (2000 bootstraps, n=5 repos)

- `pooled xgboost vs nloc_only: mean diff -0.040, 95% CI [-0.079, +0.010] -> not significant (interval excludes 0? no, n=40)`
- `pooled logistic vs nloc_only: mean diff -0.029, 95% CI [-0.058, -0.001] -> model worse (interval excludes 0? yes, n=40)`
- `pooled xgboost vs per-repo xgboost: mean diff +0.030, 95% CI [-0.028, +0.085] -> not significant (interval excludes 0? no, n=40)`
- `pooled xgboost (no age) vs pooled xgboost (with age): mean diff -0.003, 95% CI [-0.044, +0.034] -> not significant (interval excludes 0? no, n=40)`
- `per_repo_xgboost_small vs random: mean diff +0.291, 95% CI [+0.219, +0.362] -> model better (interval excludes 0? yes, n=40)`
- `per_repo_xgboost_small vs nloc_only: mean diff -0.017, 95% CI [-0.050, +0.014] -> not significant (interval excludes 0? no, n=40)`

## Overall Paired Per-Cutoff ROC-AUC Comparisons — all repos including insufficient (2000 bootstraps, n=7 repos)

- `pooled xgboost vs nloc_only: mean diff -0.110, 95% CI [-0.173, -0.051] -> model worse (interval excludes 0? yes, n=58)`
- `pooled logistic vs nloc_only: mean diff -0.038, 95% CI [-0.069, -0.011] -> model worse (interval excludes 0? yes, n=58)`
- `pooled xgboost vs per-repo xgboost: mean diff -0.046, 95% CI [-0.120, +0.022] -> not significant (interval excludes 0? no, n=58)`
- `pooled xgboost (no age) vs pooled xgboost (with age): mean diff +0.043, 95% CI [-0.002, +0.091] -> not significant (interval excludes 0? no, n=58)`
- `per_repo_xgboost_small vs random: mean diff +0.298, 95% CI [+0.232, +0.363] -> model better (interval excludes 0? yes, n=58)`
- `per_repo_xgboost_small vs nloc_only: mean diff -0.021, 95% CI [-0.052, +0.009] -> not significant (interval excludes 0? no, n=58)`

## Sanity checks

- `Sanity target: held-out `requests` (train_pooled=13830, test=434)`
- `Label-permutation null check (30 shuffles): real_auc 0.509 mean 0.385 sd 0.078 max 0.550 p=0.0968 -> NOT SIGNIFICANT`
- `Split integrity check (30 shuffles): mean 0.499 sd 0.054 max 0.629 -> PASS`

## Held-Out Repo: `click`

- test_cutoffs=8 | valid_cutoffs=7 | test_positives=43 | status=ok | first `2024-08-29` | rows=132 | train_pooled=19071 | train_own=657

```text
                          model              ROC-AUC               PR-AUC                  P@5             lift@10%        recall@20%LOC  test_cutoffs  valid_cutoffs  test_positives status
                         random 0.541 [0.472, 0.611] 0.385 [0.210, 0.549] 0.371 [0.143, 0.600] 0.576 [0.190, 0.962] 0.100 [0.036, 0.171]             8              7              43     ok
                     churn_only 0.658 [0.509, 0.837] 0.526 [0.374, 0.734] 0.600 [0.400, 0.829] 3.605 [1.650, 5.600] 0.000 [0.000, 0.000]             8              7              43     ok
                      nloc_only 0.744 [0.680, 0.818] 0.603 [0.412, 0.796] 0.600 [0.371, 0.829] 2.617 [1.913, 3.391] 0.000 [0.000, 0.000]             8              7              43     ok
                  churn_density 0.599 [0.468, 0.767] 0.397 [0.266, 0.551] 0.543 [0.371, 0.743] 1.830 [0.607, 3.012] 0.156 [0.036, 0.279]             8              7              43     ok
              per_repo_logistic 0.708 [0.621, 0.802] 0.520 [0.345, 0.727] 0.600 [0.400, 0.800] 2.296 [1.219, 3.250] 0.000 [0.000, 0.000]             8              7              43     ok
       per_repo_logistic_no_age 0.669 [0.559, 0.771] 0.477 [0.284, 0.711] 0.571 [0.314, 0.800] 2.010 [1.141, 2.812] 0.000 [0.000, 0.000]             8              7              43     ok
               per_repo_xgboost 0.712 [0.608, 0.805] 0.557 [0.374, 0.760] 0.543 [0.314, 0.771] 2.454 [1.684, 3.322] 0.000 [0.000, 0.000]             8              7              43     ok
        per_repo_xgboost_no_age 0.710 [0.611, 0.811] 0.550 [0.348, 0.780] 0.571 [0.343, 0.800] 2.617 [1.913, 3.391] 0.047 [0.000, 0.087]             8              7              43     ok
         per_repo_xgboost_small 0.721 [0.595, 0.844] 0.544 [0.356, 0.778] 0.600 [0.400, 0.771] 2.617 [1.913, 3.391] 0.000 [0.000, 0.000]             8              7              43     ok
  per_repo_xgboost_small_no_age 0.718 [0.597, 0.830] 0.544 [0.349, 0.786] 0.629 [0.429, 0.829] 2.617 [1.913, 3.391] 0.000 [0.000, 0.000]             8              7              43     ok
                pooled_logistic 0.718 [0.579, 0.858] 0.581 [0.388, 0.800] 0.657 [0.429, 0.857] 2.427 [1.650, 3.208] 0.000 [0.000, 0.000]             8              7              43     ok
         pooled_logistic_no_age 0.705 [0.564, 0.849] 0.571 [0.382, 0.790] 0.629 [0.371, 0.857] 2.617 [1.913, 3.391] 0.000 [0.000, 0.000]             8              7              43     ok
                 pooled_xgboost 0.633 [0.504, 0.772] 0.482 [0.301, 0.742] 0.514 [0.314, 0.715] 2.739 [1.914, 3.690] 0.020 [0.000, 0.061]             8              7              43     ok
          pooled_xgboost_no_age 0.651 [0.539, 0.799] 0.516 [0.302, 0.762] 0.543 [0.343, 0.771] 1.978 [0.975, 3.010] 0.014 [0.000, 0.043]             8              7              43     ok
           pooled_xgboost_small 0.690 [0.574, 0.830] 0.531 [0.337, 0.769] 0.629 [0.429, 0.857] 2.454 [1.684, 3.322] 0.000 [0.000, 0.000]             8              7              43     ok
    pooled_xgboost_small_no_age 0.695 [0.574, 0.839] 0.534 [0.350, 0.773] 0.629 [0.371, 0.857] 2.263 [1.463, 3.160] 0.000 [0.000, 0.000]             8              7              43     ok
            pooled_own_logistic 0.717 [0.581, 0.857] 0.579 [0.384, 0.799] 0.657 [0.429, 0.857] 2.617 [1.913, 3.391] 0.000 [0.000, 0.000]             8              7              43     ok
     pooled_own_logistic_no_age 0.707 [0.566, 0.854] 0.572 [0.380, 0.796] 0.629 [0.371, 0.857] 2.617 [1.913, 3.391] 0.000 [0.000, 0.000]             8              7              43     ok
             pooled_own_xgboost 0.640 [0.519, 0.787] 0.480 [0.304, 0.718] 0.543 [0.371, 0.743] 2.454 [1.684, 3.322] 0.000 [0.000, 0.000]             8              7              43     ok
      pooled_own_xgboost_no_age 0.667 [0.552, 0.815] 0.526 [0.324, 0.771] 0.543 [0.343, 0.743] 2.454 [1.684, 3.322] 0.014 [0.000, 0.043]             8              7              43     ok
       pooled_own_xgboost_small 0.710 [0.597, 0.845] 0.549 [0.349, 0.783] 0.657 [0.429, 0.857] 2.454 [1.684, 3.322] 0.000 [0.000, 0.000]             8              7              43     ok
pooled_own_xgboost_small_no_age 0.698 [0.576, 0.841] 0.538 [0.341, 0.775] 0.629 [0.371, 0.857] 2.263 [1.463, 3.160] 0.000 [0.000, 0.000]             8              7              43     ok
```

Paired per-cutoff ROC-AUC comparisons:

- `pooled xgboost vs nloc_only: insufficient (n=7)`
- `pooled logistic vs nloc_only: insufficient (n=7)`
- `pooled xgboost vs per-repo xgboost: insufficient (n=7)`
- `pooled xgboost (no age) vs pooled xgboost (with age): insufficient (n=7)`
- `per_repo_xgboost_small vs random: insufficient (n=7)`
- `per_repo_xgboost_small vs nloc_only: insufficient (n=7)`

## Held-Out Repo: `flask`

- test_cutoffs=15 | valid_cutoffs=11 | test_positives=30 | status=ok | first `2023-01-28` | rows=354 | train_pooled=15749 | train_own=1590

```text
                          model              ROC-AUC               PR-AUC                  P@5             lift@10%        recall@20%LOC  test_cutoffs  valid_cutoffs  test_positives status
                         random 0.444 [0.325, 0.574] 0.107 [0.046, 0.194] 0.055 [0.000, 0.109] 0.333 [0.000, 1.000] 0.098 [0.000, 0.205]            15             11              30     ok
                     churn_only 0.691 [0.575, 0.849] 0.178 [0.087, 0.391] 0.309 [0.145, 0.455] 1.515 [0.333, 2.820] 0.098 [0.000, 0.212]            15             11              30     ok
                      nloc_only 0.718 [0.629, 0.810] 0.174 [0.089, 0.318] 0.236 [0.091, 0.382] 1.788 [0.545, 3.030] 0.057 [0.000, 0.159]            15             11              30     ok
                  churn_density 0.650 [0.539, 0.793] 0.121 [0.069, 0.241] 0.200 [0.073, 0.327] 0.545 [0.000, 1.364] 0.189 [0.030, 0.394]            15             11              30     ok
              per_repo_logistic 0.665 [0.585, 0.756] 0.141 [0.086, 0.237] 0.182 [0.055, 0.327] 0.606 [0.000, 1.485] 0.042 [0.000, 0.102]            15             11              30     ok
       per_repo_logistic_no_age 0.660 [0.572, 0.737] 0.139 [0.081, 0.239] 0.200 [0.073, 0.364] 1.470 [0.333, 2.728] 0.042 [0.000, 0.102]            15             11              30     ok
               per_repo_xgboost 0.597 [0.501, 0.718] 0.186 [0.087, 0.366] 0.182 [0.091, 0.273] 2.606 [0.636, 5.122] 0.254 [0.076, 0.440]            15             11              30     ok
        per_repo_xgboost_no_age 0.603 [0.484, 0.735] 0.213 [0.088, 0.435] 0.164 [0.073, 0.255] 3.394 [0.667, 6.548] 0.242 [0.061, 0.439]            15             11              30     ok
         per_repo_xgboost_small 0.677 [0.610, 0.771] 0.160 [0.086, 0.313] 0.200 [0.091, 0.309] 2.258 [0.273, 4.744] 0.106 [0.000, 0.212]            15             11              30     ok
  per_repo_xgboost_small_no_age 0.647 [0.582, 0.736] 0.144 [0.084, 0.260] 0.182 [0.073, 0.291] 2.803 [0.682, 5.273] 0.208 [0.053, 0.409]            15             11              30     ok
                pooled_logistic 0.686 [0.620, 0.776] 0.197 [0.109, 0.334] 0.255 [0.091, 0.436] 1.515 [0.332, 2.925] 0.057 [0.000, 0.159]            15             11              30     ok
         pooled_logistic_no_age 0.694 [0.609, 0.778] 0.170 [0.101, 0.270] 0.255 [0.127, 0.382] 2.288 [0.879, 3.591] 0.023 [0.000, 0.068]            15             11              30     ok
                 pooled_xgboost 0.655 [0.537, 0.774] 0.198 [0.085, 0.363] 0.255 [0.109, 0.400] 2.061 [0.333, 4.516] 0.129 [0.030, 0.242]            15             11              30     ok
          pooled_xgboost_no_age 0.715 [0.634, 0.807] 0.193 [0.106, 0.333] 0.236 [0.091, 0.400] 2.288 [0.879, 3.591] 0.133 [0.030, 0.258]            15             11              30     ok
           pooled_xgboost_small 0.709 [0.614, 0.817] 0.220 [0.094, 0.401] 0.236 [0.073, 0.400] 3.258 [1.273, 5.137] 0.140 [0.042, 0.243]            15             11              30     ok
    pooled_xgboost_small_no_age 0.713 [0.625, 0.813] 0.214 [0.114, 0.361] 0.291 [0.145, 0.455] 2.561 [0.969, 4.076] 0.045 [0.000, 0.114]            15             11              30     ok
            pooled_own_logistic 0.684 [0.618, 0.774] 0.195 [0.109, 0.328] 0.236 [0.091, 0.418] 1.515 [0.332, 2.925] 0.057 [0.000, 0.159]            15             11              30     ok
     pooled_own_logistic_no_age 0.694 [0.612, 0.779] 0.173 [0.102, 0.271] 0.236 [0.109, 0.382] 2.288 [0.879, 3.591] 0.023 [0.000, 0.068]            15             11              30     ok
             pooled_own_xgboost 0.636 [0.504, 0.769] 0.213 [0.085, 0.386] 0.236 [0.109, 0.382] 1.788 [0.545, 3.030] 0.117 [0.023, 0.227]            15             11              30     ok
      pooled_own_xgboost_no_age 0.661 [0.573, 0.771] 0.228 [0.115, 0.391] 0.236 [0.109, 0.364] 2.212 [0.545, 4.122] 0.117 [0.023, 0.227]            15             11              30     ok
       pooled_own_xgboost_small 0.710 [0.621, 0.817] 0.244 [0.098, 0.449] 0.255 [0.091, 0.436] 3.303 [0.939, 5.758] 0.152 [0.045, 0.258]            15             11              30     ok
pooled_own_xgboost_small_no_age 0.704 [0.620, 0.801] 0.203 [0.106, 0.338] 0.273 [0.109, 0.436] 2.288 [0.879, 3.591] 0.045 [0.000, 0.114]            15             11              30     ok
```

Paired per-cutoff ROC-AUC comparisons:

- `pooled xgboost vs nloc_only: mean diff -0.027, 95% CI [-0.147, +0.130] -> not significant (interval excludes 0? no, n=11)`
- `pooled logistic vs nloc_only: mean diff +0.005, 95% CI [-0.041, +0.055] -> not significant (interval excludes 0? no, n=11)`
- `pooled xgboost vs per-repo xgboost: mean diff +0.056, 95% CI [-0.086, +0.191] -> not significant (interval excludes 0? no, n=11)`
- `pooled xgboost (no age) vs pooled xgboost (with age): mean diff +0.047, 95% CI [-0.084, +0.151] -> not significant (interval excludes 0? no, n=11)`
- `per_repo_xgboost_small vs random: mean diff +0.270, 95% CI [+0.101, +0.454] -> model better (interval excludes 0? yes, n=11)`
- `per_repo_xgboost_small vs nloc_only: mean diff -0.008, 95% CI [-0.090, +0.074] -> not significant (interval excludes 0? no, n=11)`

## Held-Out Repo: `httpx`

- test_cutoffs=11 | valid_cutoffs=5 | test_positives=8 | status=insufficient | first `2024-03-08` | rows=256 | train_pooled=18620 | train_own=418

```text
                          model              ROC-AUC               PR-AUC                  P@5             lift@10%        recall@20%LOC  test_cutoffs  valid_cutoffs  test_positives       status
                         random 0.546 [0.348, 0.933] 0.064 [0.021, 0.288] 0.120 [0.040, 0.200] 2.400 [0.000, 7.200] 0.400 [0.000, 0.800]            11              5               8 insufficient
                     churn_only 0.677 [0.525, 0.946] 0.079 [0.038, 0.242] 0.080 [0.000, 0.160] 2.300 [0.000, 6.900] 0.000 [0.000, 0.000]            11              5               8 insufficient
                      nloc_only 0.711 [0.651, 0.826] 0.058 [0.023, 0.126] 0.120 [0.040, 0.200] 0.600 [0.000, 1.800] 0.000 [0.000, 0.000]            11              5               8 insufficient
                  churn_density 0.651 [0.493, 0.929] 0.070 [0.031, 0.241] 0.040 [0.000, 0.120] 2.300 [0.000, 6.900] 0.450 [0.050, 0.801]            11              5               8 insufficient
              per_repo_logistic 0.739 [0.462, 0.933] 0.128 [0.028, 0.584] 0.120 [0.000, 0.280] 2.400 [0.000, 7.200] 0.250 [0.000, 0.650]            11              5               8 insufficient
       per_repo_logistic_no_age 0.721 [0.385, 0.931] 0.105 [0.027, 0.559] 0.160 [0.000, 0.360] 3.000 [0.000, 7.800] 0.250 [0.000, 0.650]            11              5               8 insufficient
               per_repo_xgboost 0.649 [0.406, 0.922] 0.068 [0.022, 0.273] 0.080 [0.000, 0.160] 2.400 [0.000, 7.200] 0.200 [0.000, 0.600]            11              5               8 insufficient
        per_repo_xgboost_no_age 0.627 [0.492, 0.874] 0.059 [0.025, 0.135] 0.120 [0.000, 0.280] 0.000 [0.000, 0.000] 0.000 [0.000, 0.000]            11              5               8 insufficient
         per_repo_xgboost_small 0.693 [0.538, 0.953] 0.097 [0.029, 0.464] 0.160 [0.040, 0.280] 2.400 [0.000, 7.200] 0.200 [0.000, 0.600]            11              5               8 insufficient
  per_repo_xgboost_small_no_age 0.710 [0.567, 0.941] 0.101 [0.031, 0.465] 0.120 [0.000, 0.280] 2.400 [0.000, 7.200] 0.200 [0.000, 0.600]            11              5               8 insufficient
                pooled_logistic 0.777 [0.703, 0.931] 0.085 [0.054, 0.156] 0.160 [0.080, 0.200] 0.000 [0.000, 0.000] 0.000 [0.000, 0.000]            11              5               8 insufficient
         pooled_logistic_no_age 0.765 [0.703, 0.931] 0.085 [0.053, 0.159] 0.160 [0.080, 0.200] 0.000 [0.000, 0.000] 0.000 [0.000, 0.000]            11              5               8 insufficient
                 pooled_xgboost 0.816 [0.676, 0.973] 0.152 [0.072, 0.333] 0.200 [0.080, 0.320] 2.900 [0.000, 7.500] 0.050 [0.000, 0.150]            11              5               8 insufficient
          pooled_xgboost_no_age 0.742 [0.653, 0.944] 0.136 [0.042, 0.308] 0.160 [0.040, 0.280] 2.900 [0.000, 7.500] 0.050 [0.000, 0.150]            11              5               8 insufficient
           pooled_xgboost_small 0.821 [0.749, 0.982] 0.145 [0.090, 0.388] 0.240 [0.200, 0.320] 4.700 [0.000, 9.500] 0.200 [0.000, 0.600]            11              5               8 insufficient
    pooled_xgboost_small_no_age 0.811 [0.740, 0.978] 0.166 [0.088, 0.371] 0.240 [0.200, 0.320] 4.700 [0.000, 9.500] 0.000 [0.000, 0.000]            11              5               8 insufficient
            pooled_own_logistic 0.780 [0.712, 0.939] 0.086 [0.052, 0.174] 0.160 [0.080, 0.200] 2.400 [0.000, 7.200] 0.000 [0.000, 0.000]            11              5               8 insufficient
     pooled_own_logistic_no_age 0.775 [0.714, 0.933] 0.085 [0.052, 0.157] 0.120 [0.040, 0.200] 0.000 [0.000, 0.000] 0.000 [0.000, 0.000]            11              5               8 insufficient
             pooled_own_xgboost 0.808 [0.671, 0.972] 0.142 [0.071, 0.278] 0.160 [0.040, 0.280] 2.400 [0.000, 7.200] 0.200 [0.000, 0.600]            11              5               8 insufficient
      pooled_own_xgboost_no_age 0.809 [0.726, 0.984] 0.174 [0.094, 0.365] 0.200 [0.080, 0.320] 3.000 [0.000, 7.800] 0.250 [0.000, 0.650]            11              5               8 insufficient
       pooled_own_xgboost_small 0.807 [0.722, 0.988] 0.142 [0.084, 0.500] 0.200 [0.080, 0.320] 4.700 [0.000, 9.500] 0.200 [0.000, 0.600]            11              5               8 insufficient
pooled_own_xgboost_small_no_age 0.802 [0.730, 0.984] 0.144 [0.084, 0.386] 0.240 [0.200, 0.320] 4.700 [0.000, 9.500] 0.200 [0.000, 0.600]            11              5               8 insufficient
```

Paired per-cutoff ROC-AUC comparisons:

- `pooled xgboost vs nloc_only: insufficient (n=5)`
- `pooled logistic vs nloc_only: insufficient (n=5)`
- `pooled xgboost vs per-repo xgboost: insufficient (n=5)`
- `pooled xgboost (no age) vs pooled xgboost (with age): insufficient (n=5)`
- `per_repo_xgboost_small vs random: insufficient (n=5)`
- `per_repo_xgboost_small vs nloc_only: insufficient (n=5)`

## Held-Out Repo: `jinja`

- test_cutoffs=10 | valid_cutoffs=6 | test_positives=33 | status=ok | first `2022-12-04` | rows=260 | train_pooled=14948 | train_own=2226

```text
                          model              ROC-AUC               PR-AUC                  P@5             lift@10%        recall@20%LOC  test_cutoffs  valid_cutoffs  test_positives status
                         random 0.537 [0.398, 0.631] 0.162 [0.058, 0.308] 0.233 [0.067, 0.433] 2.105 [0.372, 4.754] 0.275 [0.058, 0.580]            10              6              33     ok
                     churn_only 0.581 [0.412, 0.746] 0.198 [0.047, 0.398] 0.267 [0.133, 0.367] 1.153 [0.525, 1.777] 0.090 [0.017, 0.174]            10              6              33     ok
                      nloc_only 0.745 [0.715, 0.790] 0.237 [0.095, 0.421] 0.433 [0.200, 0.633] 1.755 [0.744, 2.960] 0.069 [0.000, 0.153]            10              6              33     ok
                  churn_density 0.552 [0.387, 0.693] 0.165 [0.040, 0.357] 0.267 [0.100, 0.467] 0.792 [0.241, 1.396] 0.151 [0.045, 0.268]            10              6              33     ok
              per_repo_logistic 0.704 [0.650, 0.757] 0.208 [0.092, 0.396] 0.367 [0.100, 0.634] 0.913 [0.263, 1.635] 0.057 [0.000, 0.140]            10              6              33     ok
       per_repo_logistic_no_age 0.695 [0.636, 0.749] 0.200 [0.087, 0.384] 0.367 [0.100, 0.634] 0.913 [0.263, 1.635] 0.057 [0.000, 0.140]            10              6              33     ok
               per_repo_xgboost 0.714 [0.652, 0.761] 0.241 [0.072, 0.465] 0.367 [0.067, 0.700] 1.298 [0.525, 2.045] 0.150 [0.061, 0.236]            10              6              33     ok
        per_repo_xgboost_no_age 0.726 [0.656, 0.777] 0.253 [0.077, 0.497] 0.400 [0.067, 0.733] 1.429 [0.602, 2.256] 0.180 [0.069, 0.291]            10              6              33     ok
         per_repo_xgboost_small 0.725 [0.652, 0.799] 0.236 [0.063, 0.507] 0.433 [0.133, 0.767] 1.298 [0.525, 2.045] 0.133 [0.061, 0.205]            10              6              33     ok
  per_repo_xgboost_small_no_age 0.722 [0.644, 0.796] 0.223 [0.065, 0.486] 0.400 [0.133, 0.667] 1.525 [0.683, 2.386] 0.162 [0.033, 0.329]            10              6              33     ok
                pooled_logistic 0.705 [0.643, 0.759] 0.208 [0.085, 0.389] 0.367 [0.200, 0.533] 1.514 [0.530, 2.718] 0.057 [0.000, 0.140]            10              6              33     ok
         pooled_logistic_no_age 0.696 [0.619, 0.766] 0.207 [0.075, 0.384] 0.367 [0.200, 0.533] 1.153 [0.525, 1.777] 0.057 [0.000, 0.140]            10              6              33     ok
                 pooled_xgboost 0.741 [0.703, 0.792] 0.347 [0.218, 0.527] 0.433 [0.200, 0.634] 3.114 [1.260, 5.555] 0.300 [0.105, 0.597]            10              6              33     ok
          pooled_xgboost_no_age 0.680 [0.604, 0.744] 0.195 [0.066, 0.412] 0.333 [0.100, 0.567] 1.153 [0.525, 1.777] 0.047 [0.000, 0.108]            10              6              33     ok
           pooled_xgboost_small 0.721 [0.634, 0.795] 0.208 [0.074, 0.409] 0.400 [0.267, 0.533] 2.213 [0.433, 5.004] 0.057 [0.000, 0.140]            10              6              33     ok
    pooled_xgboost_small_no_age 0.714 [0.622, 0.793] 0.205 [0.070, 0.406] 0.400 [0.267, 0.533] 0.768 [0.144, 1.490] 0.015 [0.000, 0.045]            10              6              33     ok
            pooled_own_logistic 0.694 [0.619, 0.762] 0.202 [0.074, 0.385] 0.367 [0.200, 0.533] 1.514 [0.530, 2.718] 0.057 [0.000, 0.140]            10              6              33     ok
     pooled_own_logistic_no_age 0.692 [0.606, 0.770] 0.203 [0.072, 0.390] 0.333 [0.133, 0.533] 0.913 [0.263, 1.635] 0.072 [0.000, 0.155]            10              6              33     ok
             pooled_own_xgboost 0.753 [0.707, 0.800] 0.296 [0.093, 0.537] 0.500 [0.233, 0.767] 1.429 [0.602, 2.256] 0.091 [0.028, 0.161]            10              6              33     ok
      pooled_own_xgboost_no_age 0.685 [0.592, 0.771] 0.212 [0.060, 0.490] 0.367 [0.067, 0.700] 1.068 [0.241, 2.009] 0.108 [0.028, 0.211]            10              6              33     ok
       pooled_own_xgboost_small 0.716 [0.634, 0.787] 0.210 [0.074, 0.410] 0.400 [0.267, 0.533] 0.637 [0.131, 1.359] 0.057 [0.000, 0.140]            10              6              33     ok
pooled_own_xgboost_small_no_age 0.706 [0.615, 0.780] 0.196 [0.068, 0.396] 0.433 [0.267, 0.600] 1.140 [0.505, 1.871] 0.030 [0.000, 0.091]            10              6              33     ok
```

Paired per-cutoff ROC-AUC comparisons:

- `pooled xgboost vs nloc_only: insufficient (n=6)`
- `pooled logistic vs nloc_only: insufficient (n=6)`
- `pooled xgboost vs per-repo xgboost: insufficient (n=6)`
- `pooled xgboost (no age) vs pooled xgboost (with age): insufficient (n=6)`
- `per_repo_xgboost_small vs random: insufficient (n=6)`
- `per_repo_xgboost_small vs nloc_only: insufficient (n=6)`

## Held-Out Repo: `requests`

- test_cutoffs=24 | valid_cutoffs=13 | test_positives=26 | status=insufficient | first `2020-12-22` | rows=434 | train_pooled=13830 | train_own=569

```text
                          model              ROC-AUC               PR-AUC                  P@5             lift@10%        recall@20%LOC  test_cutoffs  valid_cutoffs  test_positives       status
                         random 0.460 [0.350, 0.530] 0.055 [0.025, 0.107] 0.062 [0.000, 0.185] 0.288 [0.000, 0.750] 0.032 [0.000, 0.083]            24             13              26 insufficient
                     churn_only 0.594 [0.476, 0.725] 0.094 [0.048, 0.193] 0.200 [0.092, 0.308] 2.519 [0.692, 4.846] 0.077 [0.000, 0.231]            24             13              26 insufficient
                      nloc_only 0.772 [0.695, 0.872] 0.207 [0.117, 0.358] 0.292 [0.200, 0.400] 6.154 [4.383, 8.000] 0.077 [0.000, 0.231]            24             13              26 insufficient
                  churn_density 0.540 [0.435, 0.648] 0.059 [0.032, 0.100] 0.092 [0.015, 0.200] 0.115 [0.000, 0.346] 0.051 [0.000, 0.109]            24             13              26 insufficient
              per_repo_logistic 0.789 [0.704, 0.871] 0.213 [0.119, 0.356] 0.292 [0.154, 0.446] 4.596 [2.575, 6.885] 0.000 [0.000, 0.000]            24             13              26 insufficient
       per_repo_logistic_no_age 0.747 [0.659, 0.846] 0.198 [0.107, 0.321] 0.292 [0.154, 0.447] 3.904 [1.673, 6.097] 0.077 [0.000, 0.231]            24             13              26 insufficient
               per_repo_xgboost 0.730 [0.634, 0.854] 0.176 [0.098, 0.342] 0.246 [0.154, 0.354] 4.769 [2.769, 6.885] 0.173 [0.000, 0.404]            24             13              26 insufficient
        per_repo_xgboost_no_age 0.686 [0.594, 0.810] 0.156 [0.071, 0.271] 0.246 [0.154, 0.354] 3.615 [1.500, 5.887] 0.096 [0.000, 0.269]            24             13              26 insufficient
         per_repo_xgboost_small 0.751 [0.659, 0.858] 0.173 [0.100, 0.311] 0.262 [0.154, 0.385] 6.154 [4.383, 8.000] 0.250 [0.057, 0.481]            24             13              26 insufficient
  per_repo_xgboost_small_no_age 0.732 [0.644, 0.838] 0.141 [0.079, 0.254] 0.246 [0.154, 0.354] 4.615 [2.596, 6.923] 0.077 [0.000, 0.231]            24             13              26 insufficient
                pooled_logistic 0.727 [0.635, 0.824] 0.150 [0.084, 0.245] 0.231 [0.123, 0.354] 3.038 [1.154, 5.194] 0.058 [0.000, 0.154]            24             13              26 insufficient
         pooled_logistic_no_age 0.738 [0.651, 0.833] 0.155 [0.085, 0.242] 0.262 [0.153, 0.385] 3.731 [1.731, 5.962] 0.058 [0.000, 0.154]            24             13              26 insufficient
                 pooled_xgboost 0.509 [0.382, 0.612] 0.086 [0.037, 0.182] 0.123 [0.046, 0.200] 1.154 [0.000, 2.885] 0.032 [0.000, 0.083]            24             13              26 insufficient
          pooled_xgboost_no_age 0.687 [0.604, 0.781] 0.215 [0.099, 0.366] 0.200 [0.092, 0.308] 3.038 [1.096, 5.193] 0.000 [0.000, 0.000]            24             13              26 insufficient
           pooled_xgboost_small 0.700 [0.616, 0.785] 0.155 [0.090, 0.275] 0.215 [0.108, 0.308] 3.385 [1.558, 5.462] 0.019 [0.000, 0.058]            24             13              26 insufficient
    pooled_xgboost_small_no_age 0.731 [0.642, 0.833] 0.168 [0.101, 0.267] 0.277 [0.185, 0.369] 3.519 [1.615, 5.423] 0.019 [0.000, 0.058]            24             13              26 insufficient
            pooled_own_logistic 0.741 [0.651, 0.837] 0.155 [0.088, 0.255] 0.277 [0.169, 0.385] 3.000 [1.210, 5.077] 0.058 [0.000, 0.154]            24             13              26 insufficient
     pooled_own_logistic_no_age 0.747 [0.657, 0.840] 0.161 [0.089, 0.254] 0.277 [0.169, 0.385] 4.423 [2.192, 6.654] 0.058 [0.000, 0.154]            24             13              26 insufficient
             pooled_own_xgboost 0.583 [0.461, 0.689] 0.139 [0.050, 0.263] 0.169 [0.062, 0.292] 1.788 [0.460, 3.462] 0.071 [0.000, 0.160]            24             13              26 insufficient
      pooled_own_xgboost_no_age 0.764 [0.691, 0.857] 0.213 [0.122, 0.358] 0.292 [0.200, 0.400] 3.269 [1.383, 5.423] 0.019 [0.000, 0.058]            24             13              26 insufficient
       pooled_own_xgboost_small 0.716 [0.635, 0.807] 0.155 [0.093, 0.266] 0.262 [0.154, 0.369] 2.654 [1.038, 4.559] 0.000 [0.000, 0.000]            24             13              26 insufficient
pooled_own_xgboost_small_no_age 0.740 [0.648, 0.845] 0.193 [0.117, 0.303] 0.292 [0.200, 0.400] 4.596 [2.519, 6.732] 0.096 [0.000, 0.269]            24             13              26 insufficient
```

Paired per-cutoff ROC-AUC comparisons:

- `pooled xgboost vs nloc_only: mean diff -0.392, 95% CI [-0.534, -0.259] -> model worse (interval excludes 0? yes, n=13)`
- `pooled logistic vs nloc_only: mean diff -0.110, 95% CI [-0.183, -0.035] -> model worse (interval excludes 0? yes, n=13)`
- `pooled xgboost vs per-repo xgboost: mean diff -0.364, 95% CI [-0.508, -0.213] -> model worse (interval excludes 0? yes, n=13)`
- `pooled xgboost (no age) vs pooled xgboost (with age): mean diff +0.239, 95% CI [+0.147, +0.348] -> model better (interval excludes 0? yes, n=13)`
- `per_repo_xgboost_small vs random: mean diff +0.395, 95% CI [+0.255, +0.543] -> model better (interval excludes 0? yes, n=13)`
- `per_repo_xgboost_small vs nloc_only: mean diff -0.022, 95% CI [-0.088, +0.026] -> not significant (interval excludes 0? no, n=13)`

## Held-Out Repo: `rich`

- test_cutoffs=9 | valid_cutoffs=8 | test_positives=31 | status=ok | first `2024-07-16` | rows=734 | train_pooled=18144 | train_own=1280

```text
                          model              ROC-AUC               PR-AUC                  P@5             lift@10%        recall@20%LOC  test_cutoffs  valid_cutoffs  test_positives status
                         random 0.533 [0.331, 0.611] 0.060 [0.012, 0.155] 0.050 [0.000, 0.125] 0.867 [0.000, 2.148] 0.166 [0.050, 0.291]             9              8              31     ok
                     churn_only 0.680 [0.589, 0.775] 0.106 [0.031, 0.243] 0.225 [0.075, 0.425] 3.539 [1.493, 5.772] 0.301 [0.105, 0.522]             9              8              31     ok
                      nloc_only 0.811 [0.754, 0.853] 0.154 [0.045, 0.343] 0.200 [0.000, 0.450] 3.816 [1.553, 6.379] 0.081 [0.000, 0.173]             9              8              31     ok
                  churn_density 0.657 [0.571, 0.756] 0.071 [0.022, 0.163] 0.125 [0.025, 0.250] 3.388 [1.281, 5.706] 0.260 [0.062, 0.497]             9              8              31     ok
              per_repo_logistic 0.798 [0.683, 0.843] 0.222 [0.037, 0.446] 0.200 [0.000, 0.450] 3.220 [1.025, 5.629] 0.106 [0.000, 0.225]             9              8              31     ok
       per_repo_logistic_no_age 0.767 [0.692, 0.834] 0.196 [0.034, 0.401] 0.200 [0.000, 0.450] 3.358 [1.382, 5.559] 0.106 [0.000, 0.225]             9              8              31     ok
               per_repo_xgboost 0.810 [0.737, 0.869] 0.132 [0.041, 0.285] 0.150 [0.025, 0.350] 3.238 [1.231, 5.553] 0.189 [0.022, 0.439]             9              8              31     ok
        per_repo_xgboost_no_age 0.805 [0.750, 0.872] 0.141 [0.047, 0.311] 0.200 [0.050, 0.350] 3.846 [1.495, 6.409] 0.214 [0.044, 0.464]             9              8              31     ok
         per_repo_xgboost_small 0.816 [0.751, 0.876] 0.182 [0.055, 0.394] 0.250 [0.075, 0.476] 3.433 [1.452, 5.634] 0.239 [0.050, 0.467]             9              8              31     ok
  per_repo_xgboost_small_no_age 0.798 [0.753, 0.862] 0.167 [0.047, 0.394] 0.250 [0.075, 0.476] 3.433 [1.452, 5.634] 0.231 [0.044, 0.467]             9              8              31     ok
                pooled_logistic 0.792 [0.695, 0.863] 0.185 [0.040, 0.401] 0.225 [0.000, 0.475] 5.066 [2.520, 7.551] 0.106 [0.000, 0.225]             9              8              31     ok
         pooled_logistic_no_age 0.784 [0.695, 0.860] 0.176 [0.041, 0.385] 0.200 [0.000, 0.450] 5.066 [2.520, 7.551] 0.106 [0.000, 0.225]             9              8              31     ok
                 pooled_xgboost 0.795 [0.726, 0.829] 0.185 [0.036, 0.362] 0.175 [0.000, 0.400] 3.421 [0.889, 6.329] 0.072 [0.000, 0.172]             9              8              31     ok
          pooled_xgboost_no_age 0.753 [0.710, 0.796] 0.158 [0.036, 0.308] 0.175 [0.025, 0.325] 3.848 [1.402, 6.663] 0.231 [0.041, 0.481]             9              8              31     ok
           pooled_xgboost_small 0.813 [0.753, 0.852] 0.201 [0.038, 0.434] 0.225 [0.050, 0.475] 5.066 [2.520, 7.551] 0.065 [0.000, 0.165]             9              8              31     ok
    pooled_xgboost_small_no_age 0.797 [0.747, 0.842] 0.172 [0.037, 0.380] 0.175 [0.000, 0.425] 4.991 [2.459, 7.529] 0.065 [0.000, 0.165]             9              8              31     ok
            pooled_own_logistic 0.789 [0.684, 0.855] 0.185 [0.037, 0.405] 0.225 [0.000, 0.475] 5.141 [2.525, 7.583] 0.106 [0.000, 0.225]             9              8              31     ok
     pooled_own_logistic_no_age 0.782 [0.694, 0.854] 0.176 [0.039, 0.390] 0.200 [0.000, 0.450] 5.141 [2.525, 7.583] 0.106 [0.000, 0.225]             9              8              31     ok
             pooled_own_xgboost 0.817 [0.767, 0.861] 0.193 [0.037, 0.402] 0.250 [0.075, 0.476] 3.614 [1.495, 5.846] 0.065 [0.000, 0.165]             9              8              31     ok
      pooled_own_xgboost_no_age 0.807 [0.763, 0.844] 0.167 [0.036, 0.368] 0.225 [0.050, 0.475] 3.358 [1.382, 5.559] 0.135 [0.022, 0.269]             9              8              31     ok
       pooled_own_xgboost_small 0.824 [0.772, 0.862] 0.172 [0.040, 0.399] 0.225 [0.050, 0.475] 4.714 [2.269, 7.203] 0.065 [0.000, 0.165]             9              8              31     ok
pooled_own_xgboost_small_no_age 0.808 [0.757, 0.856] 0.164 [0.038, 0.378] 0.200 [0.025, 0.475] 5.066 [2.520, 7.551] 0.127 [0.015, 0.254]             9              8              31     ok
```

Paired per-cutoff ROC-AUC comparisons:

- `pooled xgboost vs nloc_only: mean diff -0.018, 95% CI [-0.051, +0.014] -> not significant (interval excludes 0? no, n=8)`
- `pooled logistic vs nloc_only: mean diff -0.035, 95% CI [-0.094, +0.015] -> not significant (interval excludes 0? no, n=8)`
- `pooled xgboost vs per-repo xgboost: mean diff -0.012, 95% CI [-0.159, +0.113] -> not significant (interval excludes 0? no, n=8)`
- `pooled xgboost (no age) vs pooled xgboost (with age): mean diff -0.010, 95% CI [-0.034, +0.014] -> not significant (interval excludes 0? no, n=8)`
- `per_repo_xgboost_small vs random: mean diff +0.387, 95% CI [+0.243, +0.535] -> model better (interval excludes 0? yes, n=8)`
- `per_repo_xgboost_small vs nloc_only: mean diff +0.002, 95% CI [-0.089, +0.079] -> not significant (interval excludes 0? no, n=8)`

## Held-Out Repo: `scrapy`

- test_cutoffs=8 | valid_cutoffs=8 | test_positives=131 | status=ok | first `2024-11-11` | rows=1394 | train_pooled=7674 | train_own=12218

```text
                          model              ROC-AUC               PR-AUC                  P@5             lift@10%        recall@20%LOC  test_cutoffs  valid_cutoffs  test_positives status
                         random 0.521 [0.479, 0.564] 0.105 [0.051, 0.178] 0.125 [0.025, 0.250] 0.484 [0.136, 0.879] 0.231 [0.179, 0.283]             8              8             131     ok
                     churn_only 0.679 [0.616, 0.724] 0.209 [0.128, 0.276] 0.325 [0.175, 0.475] 2.940 [2.165, 3.789] 0.281 [0.196, 0.373]             8              8             131     ok
                      nloc_only 0.744 [0.723, 0.778] 0.259 [0.129, 0.395] 0.375 [0.150, 0.650] 3.772 [3.037, 4.630] 0.178 [0.072, 0.328]             8              8             131     ok
                  churn_density 0.618 [0.554, 0.666] 0.142 [0.081, 0.201] 0.175 [0.050, 0.300] 1.449 [0.701, 2.172] 0.193 [0.097, 0.284]             8              8             131     ok
              per_repo_logistic 0.707 [0.658, 0.744] 0.222 [0.103, 0.344] 0.350 [0.150, 0.600] 2.603 [1.246, 3.949] 0.140 [0.066, 0.230]             8              8             131     ok
       per_repo_logistic_no_age 0.711 [0.661, 0.748] 0.223 [0.104, 0.350] 0.300 [0.125, 0.475] 2.451 [1.224, 3.755] 0.140 [0.066, 0.230]             8              8             131     ok
               per_repo_xgboost 0.609 [0.555, 0.669] 0.131 [0.061, 0.210] 0.125 [0.050, 0.225] 1.540 [0.664, 2.495] 0.183 [0.097, 0.269]             8              8             131     ok
        per_repo_xgboost_no_age 0.585 [0.487, 0.663] 0.137 [0.067, 0.233] 0.225 [0.100, 0.375] 1.536 [0.711, 2.407] 0.185 [0.076, 0.314]             8              8             131     ok
         per_repo_xgboost_small 0.708 [0.673, 0.747] 0.161 [0.079, 0.251] 0.200 [0.075, 0.350] 1.475 [0.686, 2.466] 0.124 [0.062, 0.194]             8              8             131     ok
  per_repo_xgboost_small_no_age 0.709 [0.667, 0.749] 0.177 [0.090, 0.277] 0.175 [0.050, 0.350] 1.876 [1.053, 2.717] 0.185 [0.100, 0.270]             8              8             131     ok
                pooled_logistic 0.677 [0.631, 0.715] 0.178 [0.101, 0.262] 0.300 [0.150, 0.475] 2.816 [1.552, 4.128] 0.225 [0.092, 0.381]             8              8             131     ok
         pooled_logistic_no_age 0.686 [0.635, 0.724] 0.187 [0.103, 0.273] 0.275 [0.125, 0.450] 2.891 [1.639, 4.179] 0.186 [0.071, 0.338]             8              8             131     ok
                 pooled_xgboost 0.655 [0.627, 0.691] 0.167 [0.098, 0.262] 0.250 [0.150, 0.375] 2.750 [2.075, 3.426] 0.204 [0.122, 0.285]             8              8             131     ok
          pooled_xgboost_no_age 0.670 [0.634, 0.714] 0.156 [0.083, 0.244] 0.175 [0.025, 0.375] 2.402 [1.390, 3.290] 0.186 [0.107, 0.274]             8              8             131     ok
           pooled_xgboost_small 0.723 [0.693, 0.749] 0.213 [0.119, 0.309] 0.250 [0.075, 0.501] 3.344 [2.470, 4.395] 0.163 [0.048, 0.313]             8              8             131     ok
    pooled_xgboost_small_no_age 0.732 [0.696, 0.762] 0.218 [0.117, 0.324] 0.250 [0.075, 0.450] 3.401 [2.684, 4.334] 0.166 [0.058, 0.313]             8              8             131     ok
            pooled_own_logistic 0.697 [0.649, 0.734] 0.215 [0.110, 0.314] 0.350 [0.175, 0.575] 2.427 [1.161, 3.857] 0.174 [0.084, 0.265]             8              8             131     ok
     pooled_own_logistic_no_age 0.707 [0.659, 0.740] 0.220 [0.107, 0.330] 0.375 [0.175, 0.575] 3.039 [1.856, 4.330] 0.166 [0.074, 0.273]             8              8             131     ok
             pooled_own_xgboost 0.699 [0.665, 0.740] 0.188 [0.118, 0.279] 0.225 [0.100, 0.325] 2.213 [0.979, 3.631] 0.168 [0.065, 0.318]             8              8             131     ok
      pooled_own_xgboost_no_age 0.714 [0.687, 0.743] 0.200 [0.115, 0.297] 0.225 [0.124, 0.350] 2.937 [1.989, 4.269] 0.223 [0.108, 0.371]             8              8             131     ok
       pooled_own_xgboost_small 0.740 [0.719, 0.763] 0.228 [0.132, 0.341] 0.350 [0.125, 0.600] 2.912 [1.788, 4.102] 0.212 [0.100, 0.353]             8              8             131     ok
pooled_own_xgboost_small_no_age 0.741 [0.714, 0.766] 0.218 [0.117, 0.331] 0.300 [0.125, 0.475] 2.974 [1.782, 4.213] 0.178 [0.099, 0.270]             8              8             131     ok
```

Paired per-cutoff ROC-AUC comparisons:

- `pooled xgboost vs nloc_only: mean diff -0.082, 95% CI [-0.113, -0.054] -> model worse (interval excludes 0? yes, n=8)`
- `pooled logistic vs nloc_only: mean diff -0.109, 95% CI [-0.184, -0.056] -> model worse (interval excludes 0? yes, n=8)`
- `pooled xgboost vs per-repo xgboost: mean diff +0.035, 95% CI [-0.003, +0.080] -> not significant (interval excludes 0? no, n=8)`
- `pooled xgboost (no age) vs pooled xgboost (with age): mean diff -0.008, 95% CI [-0.039, +0.021] -> not significant (interval excludes 0? no, n=8)`
- `per_repo_xgboost_small vs random: mean diff +0.199, 95% CI [+0.145, +0.251] -> model better (interval excludes 0? yes, n=8)`
- `per_repo_xgboost_small vs nloc_only: mean diff -0.056, 95% CI [-0.084, -0.029] -> model worse (interval excludes 0? yes, n=8)`
