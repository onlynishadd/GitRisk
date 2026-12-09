# CodeRisk AI — Generated Evaluation Results

> Generated strictly from `docs/results/*.json` (`feature_schema_version=5`, `label_config_hash=e91849e8`).

## Per-Repo Walk-Forward: `requests`

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | P@5 (95% CI) | lift@10% (95% CI) |
| --- | --- | --- | --- | --- |
| `random` | 0.476 [0.416, 0.533] | 0.131 [0.092, 0.187] | 0.205 [0.142, 0.274] | 0.800 [0.281, 1.434] |
| `churn_only` | 0.776 [0.718, 0.829] | 0.316 [0.205, 0.453] | 0.363 [0.284, 0.448] | 2.404 [1.471, 3.439] |
| `max_ccn_only` | 0.746 [0.706, 0.794] | 0.281 [0.215, 0.357] | 0.479 [0.389, 0.568] | 3.212 [2.303, 4.165] |
| `nloc_only` | 0.770 [0.735, 0.809] | 0.293 [0.227, 0.379] | 0.447 [0.374, 0.526] | 5.008 [4.047, 5.947] |
| `prior_bugfixes` | 0.765 [0.722, 0.810] | 0.422 [0.316, 0.536] | 0.389 [0.300, 0.484] | 3.398 [2.351, 4.365] |
| `logistic_regression` | 0.839 [0.785, 0.892] | 0.494 [0.381, 0.623] | 0.442 [0.353, 0.532] | 3.902 [2.838, 4.949] |
| `xgboost` | 0.844 [0.793, 0.890] | 0.500 [0.380, 0.627] | 0.447 [0.363, 0.532] | 3.883 [2.896, 4.966] |
| `xgboost_small` | 0.844 [0.795, 0.888] | 0.511 [0.405, 0.633] | 0.474 [0.389, 0.563] | 3.773 [2.785, 4.723] |
| `xgboost_small_no_age` | 0.842 [0.793, 0.886] | 0.509 [0.413, 0.613] | 0.474 [0.384, 0.563] | 3.084 [2.226, 4.056] |
| `xgboost_sliding` | 0.844 [0.798, 0.886] | 0.476 [0.364, 0.605] | 0.437 [0.353, 0.526] | 3.942 [2.915, 4.929] |
| `xgboost_mono` | 0.828 [0.780, 0.875] | 0.462 [0.357, 0.588] | 0.468 [0.384, 0.547] | 3.699 [2.723, 4.800] |
| `xgboost_mono_no_age` | 0.820 [0.776, 0.861] | 0.424 [0.323, 0.544] | 0.463 [0.379, 0.537] | 3.288 [2.268, 4.335] |

| Comparison | Mean Diff | 95% CI | Direction |
| --- | ---: | --- | --- |
| `xgboost_mono vs nloc_only` | -0.005 | [-0.033, +0.020] | **not significant** |
| `xgboost_mono vs logistic_regression` | +0.000 | [-0.029, +0.031] | **not significant** |
| `xgboost_mono vs xgboost_mono_no_age` | +0.011 | [-0.001, +0.024] | **not significant** |
| `xgboost_mono vs random` | +0.413 | [+0.328, +0.503] | **model better** |
| `xgboost_small_no_age vs nloc_only` | -0.012 | [-0.035, +0.010] | **not significant** |
| `xgboost_small_no_age vs random` | +0.407 | [+0.327, +0.490] | **model better** |

- **Null check:** real ROC-AUC `0.730`, shuffled mean `0.430` (sd `0.083`, p=`0.0323`) -> `SIGNIFICANT`
- **Split integrity check:** mean ROC-AUC `0.502` (sd `0.029`, max `0.561`) -> `PASS`

## Per-Repo Walk-Forward: `rich`

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | P@5 (95% CI) | lift@10% (95% CI) |
| --- | --- | --- | --- | --- |
| `random` | 0.510 [0.459, 0.573] | 0.057 [0.039, 0.082] | 0.047 [0.012, 0.094] | 1.035 [0.156, 2.433] |
| `churn_only` | 0.745 [0.685, 0.807] | 0.240 [0.130, 0.345] | 0.271 [0.165, 0.400] | 3.687 [2.451, 5.126] |
| `max_ccn_only` | 0.750 [0.698, 0.809] | 0.172 [0.104, 0.264] | 0.212 [0.118, 0.318] | 4.574 [3.291, 6.025] |
| `nloc_only` | 0.816 [0.756, 0.866] | 0.236 [0.129, 0.377] | 0.306 [0.153, 0.471] | 4.410 [3.006, 5.857] |
| `prior_bugfixes` | 0.660 [0.587, 0.735] | 0.181 [0.102, 0.268] | 0.235 [0.118, 0.353] | 2.240 [1.033, 3.695] |
| `logistic_regression` | 0.774 [0.709, 0.833] | 0.272 [0.152, 0.404] | 0.329 [0.176, 0.482] | 3.472 [2.113, 4.635] |
| `xgboost` | 0.794 [0.751, 0.843] | 0.251 [0.147, 0.373] | 0.294 [0.176, 0.435] | 3.748 [2.410, 4.999] |
| `xgboost_small` | 0.804 [0.761, 0.853] | 0.214 [0.121, 0.391] | 0.318 [0.176, 0.471] | 3.440 [2.352, 4.623] |
| `xgboost_small_no_age` | 0.799 [0.756, 0.843] | 0.270 [0.148, 0.412] | 0.318 [0.165, 0.471] | 3.323 [1.986, 4.497] |
| `xgboost_sliding` | 0.794 [0.753, 0.843] | 0.251 [0.152, 0.364] | 0.294 [0.165, 0.412] | 3.748 [2.353, 5.069] |
| `xgboost_mono` | 0.792 [0.746, 0.843] | 0.205 [0.106, 0.349] | 0.318 [0.176, 0.471] | 3.454 [2.144, 4.743] |
| `xgboost_mono_no_age` | 0.785 [0.744, 0.824] | 0.223 [0.121, 0.346] | 0.294 [0.165, 0.447] | 4.013 [2.695, 5.206] |

| Comparison | Mean Diff | 95% CI | Direction |
| --- | ---: | --- | --- |
| `xgboost_mono vs nloc_only` | -0.028 | [-0.086, +0.035] | **not significant** |
| `xgboost_mono vs logistic_regression` | +0.039 | [-0.017, +0.109] | **not significant** |
| `xgboost_mono vs xgboost_mono_no_age` | +0.015 | [-0.012, +0.037] | **not significant** |
| `xgboost_mono vs random` | +0.229 | [+0.126, +0.325] | **model better** |
| `xgboost_small_no_age vs nloc_only` | -0.022 | [-0.076, +0.032] | **not significant** |
| `xgboost_small_no_age vs random` | +0.235 | [+0.128, +0.332] | **model better** |

- **Null check:** real ROC-AUC `0.799`, shuffled mean `0.549` (sd `0.081`, p=`0.0323`) -> `SIGNIFICANT`
- **Split integrity check:** mean ROC-AUC `0.496` (sd `0.043`, max `0.597`) -> `PASS`

## Leave-One-Repo-Out Pooled Evaluation — repos with `status=ok` only (n=5)

| Model | Macro ROC-AUC | Macro PR-AUC | Macro P@5 | Macro lift@10% | Macro recall@20%LOC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random` | 0.515 | 0.164 | 0.167 | 0.873 | 0.174 |
| `churn_only` | 0.658 | 0.243 | 0.345 | 2.551 | 0.154 |
| `nloc_only` | 0.752 | 0.285 | 0.369 | 2.750 | 0.077 |
| `churn_density` | 0.615 | 0.179 | 0.262 | 1.601 | 0.190 |
| `per_repo_logistic` | 0.716 | 0.263 | 0.340 | 1.927 | 0.069 |
| `per_repo_logistic_no_age` | 0.701 | 0.247 | 0.328 | 2.040 | 0.069 |
| `per_repo_xgboost` | 0.688 | 0.249 | 0.273 | 2.227 | 0.155 |
| `per_repo_xgboost_no_age` | 0.686 | 0.259 | 0.312 | 2.564 | 0.173 |
| `per_repo_xgboost_small` | 0.729 | 0.257 | 0.337 | 2.216 | 0.120 |
| `per_repo_xgboost_small_no_age` | 0.718 | 0.251 | 0.327 | 2.451 | 0.157 |
| `pooled_logistic` | 0.716 | 0.270 | 0.361 | 2.668 | 0.089 |
| `pooled_logistic_no_age` | 0.713 | 0.262 | 0.345 | 2.803 | 0.074 |
| `pooled_xgboost` | 0.696 | 0.276 | 0.325 | 2.817 | 0.145 |
| `pooled_xgboost_no_age` | 0.694 | 0.244 | 0.293 | 2.334 | 0.122 |
| `pooled_xgboost_small` | 0.731 | 0.275 | 0.348 | 3.267 | 0.085 |
| `pooled_xgboost_small_no_age` | 0.730 | 0.268 | 0.349 | 2.797 | 0.058 |
| `pooled_own_logistic` | 0.716 | 0.275 | 0.367 | 2.643 | 0.079 |
| `pooled_own_logistic_no_age` | 0.716 | 0.269 | 0.355 | 2.800 | 0.073 |
| `pooled_own_xgboost` | 0.709 | 0.274 | 0.351 | 2.300 | 0.088 |
| `pooled_own_xgboost_no_age` | 0.707 | 0.267 | 0.319 | 2.406 | 0.120 |
| `pooled_own_xgboost_small` | 0.740 | 0.281 | 0.377 | 2.804 | 0.097 |
| `pooled_own_xgboost_small_no_age` | 0.731 | 0.264 | 0.367 | 2.746 | 0.076 |

| Comparison | Mean Diff | 95% CI | Direction |
| --- | ---: | --- | --- |
| `pooled xgboost vs nloc_only` | -0.040 | [-0.079, +0.010] | **not significant** |
| `pooled logistic vs nloc_only` | -0.029 | [-0.058, -0.001] | **model worse** |
| `pooled xgboost vs per-repo xgboost` | +0.030 | [-0.028, +0.085] | **not significant** |
| `pooled xgboost (no age) vs pooled xgboost (with age)` | -0.003 | [-0.044, +0.034] | **not significant** |
| `per_repo_xgboost_small vs random` | +0.291 | [+0.219, +0.362] | **model better** |
| `per_repo_xgboost_small vs nloc_only` | -0.017 | [-0.050, +0.014] | **not significant** |

## Leave-One-Repo-Out Pooled Evaluation — all 7 repos including `insufficient`

| Model | Macro ROC-AUC | Macro PR-AUC | Macro P@5 | Macro lift@10% | Macro recall@20%LOC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random` | 0.512 | 0.134 | 0.145 | 1.008 | 0.186 |
| `churn_only` | 0.651 | 0.199 | 0.287 | 2.510 | 0.121 |
| `nloc_only` | 0.749 | 0.242 | 0.322 | 2.929 | 0.066 |
| `churn_density` | 0.610 | 0.146 | 0.206 | 1.489 | 0.207 |
| `per_repo_logistic` | 0.730 | 0.236 | 0.302 | 2.376 | 0.085 |
| `per_repo_logistic_no_age` | 0.710 | 0.220 | 0.299 | 2.443 | 0.096 |
| `per_repo_xgboost` | 0.689 | 0.213 | 0.242 | 2.615 | 0.164 |
| `per_repo_xgboost_no_age` | 0.677 | 0.216 | 0.275 | 2.348 | 0.138 |
| `per_repo_xgboost_small` | 0.727 | 0.222 | 0.301 | 2.805 | 0.150 |
| `per_repo_xgboost_small_no_age` | 0.719 | 0.214 | 0.286 | 2.753 | 0.152 |
| `pooled_logistic` | 0.726 | 0.226 | 0.313 | 2.339 | 0.072 |
| `pooled_logistic_no_age` | 0.724 | 0.222 | 0.307 | 2.535 | 0.061 |
| `pooled_xgboost` | 0.686 | 0.231 | 0.279 | 2.591 | 0.115 |
| `pooled_xgboost_no_age` | 0.700 | 0.224 | 0.260 | 2.515 | 0.094 |
| `pooled_xgboost_small` | 0.740 | 0.239 | 0.314 | 3.488 | 0.092 |
| `pooled_xgboost_small_no_age` | 0.742 | 0.239 | 0.323 | 3.172 | 0.044 |
| `pooled_own_logistic` | 0.729 | 0.231 | 0.325 | 2.659 | 0.064 |
| `pooled_own_logistic_no_age` | 0.729 | 0.227 | 0.310 | 2.632 | 0.061 |
| `pooled_own_xgboost` | 0.705 | 0.236 | 0.298 | 2.241 | 0.102 |
| `pooled_own_xgboost_no_age` | 0.730 | 0.246 | 0.298 | 2.614 | 0.124 |
| `pooled_own_xgboost_small` | 0.746 | 0.243 | 0.335 | 3.053 | 0.098 |
| `pooled_own_xgboost_small_no_age` | 0.743 | 0.237 | 0.338 | 3.290 | 0.097 |

| Comparison | Mean Diff | 95% CI | Direction |
| --- | ---: | --- | --- |
| `pooled xgboost vs nloc_only` | -0.110 | [-0.173, -0.051] | **model worse** |
| `pooled logistic vs nloc_only` | -0.038 | [-0.069, -0.011] | **model worse** |
| `pooled xgboost vs per-repo xgboost` | -0.046 | [-0.120, +0.022] | **not significant** |
| `pooled xgboost (no age) vs pooled xgboost (with age)` | +0.043 | [-0.002, +0.091] | **not significant** |
| `per_repo_xgboost_small vs random` | +0.298 | [+0.232, +0.363] | **model better** |
| `per_repo_xgboost_small vs nloc_only` | -0.021 | [-0.052, +0.009] | **not significant** |

- **Null check:** real ROC-AUC `0.509`, shuffled mean `0.385` (sd `0.078`, p=`0.0968`) -> `NOT SIGNIFICANT`
- **Split integrity check:** mean ROC-AUC `0.499` (sd `0.054`, max `0.629`) -> `PASS`

## Phase 10B — Strict Issue-Linked Labels (Held-Out Tail)

| Repo | Cutoffs | Test Cutoffs | Valid Cutoffs | Positives | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| `click` | 48 | 19 | 4 | 18 | insufficient |
| `flask` | 65 | 26 | 2 | 2 | insufficient |
| `httpx` | 29 | 11 | 0 | 0 | insufficient |
| `jinja` | 72 | 28 | 5 | 7 | insufficient |
| `requests` | 62 | 24 | 3 | 3 | insufficient |
| `rich` | 26 | 10 | 2 | 3 | insufficient |
| `scrapy` | 69 | 27 | 7 | 9 | insufficient |

### `A_strict_to_strict`

| Model | Macro ROC-AUC | Macro PR-AUC | Macro P@5 | Macro lift@10% |
| --- | --- | --- | --- | --- |
| `xgboost_small` | — (insufficient) | — | — | — |
| `logistic_regression` | — (insufficient) | — | — | — |
| `nloc_only` | — (insufficient) | — | — | — |
| `churn_only` | — (insufficient) | — | — | — |
| `churn_density` | — (insufficient) | — | — | — |
| `random` | — (insufficient) | — | — | — |

### `B_broad_to_strict`

| Model | Macro ROC-AUC | Macro PR-AUC | Macro P@5 | Macro lift@10% |
| --- | --- | --- | --- | --- |
| `xgboost_small` | — (insufficient) | — | — | — |
| `logistic_regression` | — (insufficient) | — | — | — |
| `nloc_only` | — (insufficient) | — | — | — |
| `churn_only` | — (insufficient) | — | — | — |
| `churn_density` | — (insufficient) | — | — | — |
| `random` | — (insufficient) | — | — | — |

| Comparison | Mean Diff | 95% CI | Direction |
| --- | ---: | --- | --- |
| `A_strict_to_strict: xgboost_small vs nloc_only` | — | — | **not tested (insufficient)** |
| `A_strict_to_strict: logistic_regression vs nloc_only` | — | — | **not tested (insufficient)** |
| `B_broad_to_strict: xgboost_small vs nloc_only` | — | — | **not tested (insufficient)** |
| `B_broad_to_strict: logistic_regression vs nloc_only` | — | — | **not tested (insufficient)** |

## Phase 10B-2 — Strict-Label Walk-Forward (exploratory, older history)

| Repo | Cutoffs | Test Cutoffs | Valid Cutoffs | Positives | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| `click` | 40 | 40 | 15 | 41 | ok |
| `flask` | 57 | 57 | 21 | 66 | ok |
| `httpx` | 21 | 21 | 1 | 1 | insufficient |
| `jinja` | 64 | 64 | 26 | 74 | ok |
| `requests` | 54 | 54 | 17 | 34 | ok |
| `rich` | 18 | 18 | 5 | 6 | insufficient |
| `scrapy` | 61 | 61 | 28 | 111 | ok |

### `A_strict_to_strict` (exploratory, older history)

| Model | Macro ROC-AUC | Macro PR-AUC | Macro P@5 | Macro lift@10% |
| --- | --- | --- | --- | --- |
| `xgboost_small` | 0.674 [0.624, 0.726] | 0.130 [0.095, 0.179] | 0.217 [0.177, 0.256] | 2.548 [1.911, 3.232] |
| `logistic_regression` | 0.675 [0.628, 0.725] | 0.119 [0.091, 0.164] | 0.185 [0.152, 0.223] | 2.394 [1.818, 3.017] |
| `nloc_only` | 0.728 [0.702, 0.757] | 0.094 [0.072, 0.125] | 0.222 [0.185, 0.261] | 3.338 [2.680, 4.075] |
| `churn_only` | 0.691 [0.651, 0.730] | 0.087 [0.065, 0.128] | 0.212 [0.171, 0.256] | 2.533 [1.881, 3.252] |
| `random` | 0.476 [0.442, 0.511] | 0.037 [0.030, 0.056] | 0.079 [0.055, 0.104] | 0.776 [0.418, 1.261] |

### `B_broad_to_strict` (exploratory, older history)

| Model | Macro ROC-AUC | Macro PR-AUC | Macro P@5 | Macro lift@10% |
| --- | --- | --- | --- | --- |
| `xgboost_small` | 0.734 [0.699, 0.769] | 0.138 [0.104, 0.184] | 0.236 [0.200, 0.275] | 2.839 [2.196, 3.555] |
| `logistic_regression` | 0.712 [0.677, 0.747] | 0.130 [0.098, 0.183] | 0.201 [0.161, 0.244] | 2.536 [2.024, 3.089] |
| `nloc_only` | 0.728 [0.702, 0.757] | 0.094 [0.072, 0.125] | 0.222 [0.185, 0.261] | 3.338 [2.680, 4.075] |
| `churn_only` | 0.691 [0.651, 0.730] | 0.087 [0.065, 0.128] | 0.212 [0.171, 0.256] | 2.533 [1.881, 3.252] |
| `random` | 0.476 [0.442, 0.511] | 0.037 [0.030, 0.056] | 0.079 [0.055, 0.104] | 0.776 [0.418, 1.261] |

| Comparison | Mean Diff | 95% CI | Direction |
| --- | ---: | --- | --- |
| `A_strict_to_strict: xgboost_small vs nloc_only` | -0.089 | [-0.129, -0.050] | **model worse** |
| `A_strict_to_strict: logistic_regression vs nloc_only` | -0.141 | [-0.191, -0.099] | **model worse** |
| `B_broad_to_strict: xgboost_small vs nloc_only` | -0.026 | [-0.050, -0.002] | **model worse** |
| `B_broad_to_strict: logistic_regression vs nloc_only` | -0.076 | [-0.112, -0.043] | **model worse** |

## Phase 10C Amendment A1 — PR Risk & JIT Backtest (v2)

- **Outcome:** a later bug-fix commit touches one of the same files within 90 days
- **Shipped Scorer:** `jit` | **Status:** `partially validated`

| Scorer | ROC-AUC (95% CI) | PR-AUC (95% CI) | P@20% (95% CI) | lift@20% (95% CI) |
| --- | --- | --- | --- | --- |
| `size_baseline` | 0.604 [0.578, 0.629] | 0.548 [0.504, 0.595] | 0.597 [0.537, 0.653] | 1.284 [1.186, 1.376] |
| `files_baseline` | 0.580 [0.561, 0.599] | 0.540 [0.506, 0.576] | 0.659 [0.577, 0.686] | 1.417 [1.262, 1.463] |
| `max_file_nloc` | 0.693 [0.659, 0.725] | 0.640 [0.574, 0.699] | 0.671 [0.580, 0.738] | 1.442 [1.291, 1.550] |
| `max_file_ccn` | 0.671 [0.634, 0.703] | 0.601 [0.541, 0.659] | 0.620 [0.525, 0.703] | 1.334 [1.168, 1.471] |
| `touched_files_prior_bugfixes` | 0.708 [0.679, 0.735] | 0.666 [0.617, 0.711] | 0.781 [0.706, 0.826] | 1.680 [1.546, 1.771] |
| `author_experience` | 0.462 [0.429, 0.497] | 0.436 [0.400, 0.473] | 0.457 [0.349, 0.458] | 0.984 [0.769, 0.969] |
| `churn_touched_files_90d` | 0.727 [0.697, 0.754] | 0.682 [0.621, 0.736] | 0.748 [0.673, 0.811] | 1.609 [1.490, 1.715] |
| `file_model_max` | 0.692 [0.654, 0.727] | 0.655 [0.606, 0.701] | 0.738 [0.684, 0.786] | 1.588 [1.473, 1.711] |
| `file_model_mean` | 0.649 [0.609, 0.685] | 0.613 [0.564, 0.659] | 0.702 [0.635, 0.759] | 1.509 [1.399, 1.627] |
| `phase8` | 0.666 [0.633, 0.696] | 0.581 [0.531, 0.625] | 0.643 [0.557, 0.686] | 1.384 [1.231, 1.452] |
| `jit` | 0.721 [0.688, 0.752] | 0.690 [0.640, 0.737] | 0.767 [0.699, 0.815] | 1.651 [1.525, 1.745] |

| Comparison | Mean Diff | 95% CI | Direction |
| --- | ---: | --- | --- |
| `jit vs size_baseline` | +0.117 | [+0.082, +0.154] | **model better** |
| `jit vs files_baseline` | +0.141 | [+0.107, +0.174] | **model better** |
| `jit vs max_file_nloc` | +0.028 | [-0.008, +0.065] | **not significant** |
| `jit vs max_file_ccn` | +0.051 | [+0.015, +0.090] | **model better** |
| `jit vs touched_files_prior_bugfixes` | +0.013 | [-0.018, +0.042] | **not significant** |
| `jit vs author_experience` | +0.259 | [+0.214, +0.298] | **excluded: baseline below chance** |
| `jit vs churn_touched_files_90d` | -0.006 | [-0.039, +0.027] | **not significant** |

### Heuristic Percentile Level Rates (`High >= 90th`, `Medium >= 70th`, `Low < 70th`)

| Band | Count | Outcome Rate (95% CI) |
| --- | ---: | --- |
| High | 264 | 0.750 [0.670, 0.817] |
| Medium | 516 | 0.659 [0.593, 0.716] |
| Low | 1799 | 0.367 [0.332, 0.404] |
| **High / Low ratio** | — | **2.041 [1.790, 2.320]** |

## Dataset Mining & Feature Build Timings (Cold Build After `clean-cache`)

| Repo | Rows | Cutoffs | Positives | Cold Build Time (s) |
| --- | ---: | ---: | ---: | ---: |
| `requests` | 1003 | 62 | 173 | 26.484 |
| `rich` | 2014 | 26 | 235 | 64.406 |
| `flask` | 1944 | 65 | 220 | 66.266 |
| `click` | 789 | 48 | 160 | 27.453 |
| `jinja` | 2486 | 72 | 275 | 69.000 |
| `httpx` | 674 | 29 | 92 | 37.468 |
| `scrapy` | 13612 | 69 | 910 | 255.734 |

- **Cold build time (7 repos):** mean `78.116 s` | max `255.734 s` | total `546.811 s` across `22522` rows (replaces the previous PyDriller pipeline, kept behind `--legacy`).
