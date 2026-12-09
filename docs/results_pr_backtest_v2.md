# CodeRisk AI Phase 10C Amendment A1 — Strengthened PR Backtest (v2)

- **Outcome measured:** a later bug-fix commit touches one of the same files within 90 days.
- **OK repos (`>= 150` scored commits and `>= 30` positives):** requests, rich, flask, click, jinja, httpx, scrapy

## Repository Sufficiency Summary

```text
    repo  scored_commits  positives  positive_rate  non_bugfix_commits  non_bugfix_positives status
requests             400        230         0.5750                 315                   179     ok
    rich             400        206         0.5150                 299                   158     ok
   flask             400        194         0.4850                 323                   160     ok
   click             400        212         0.5300                 304                   154     ok
   jinja             400        156         0.3900                 311                   118     ok
   httpx             179         53         0.2961                 148                    46     ok
  scrapy             400        148         0.3700                 329                   128     ok
```

## Pooled Results — All Scored Commits (n=2579, positives=1199)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.604 [0.578, 0.629] 0.548 [0.504, 0.595] 0.597 [0.537, 0.653] 1.284 [1.186, 1.376]
              files_baseline 0.580 [0.561, 0.599] 0.540 [0.506, 0.576] 0.659 [0.577, 0.686] 1.417 [1.262, 1.463]
               max_file_nloc 0.693 [0.659, 0.725] 0.640 [0.574, 0.699] 0.671 [0.580, 0.738] 1.442 [1.291, 1.550]
                max_file_ccn 0.671 [0.634, 0.703] 0.601 [0.541, 0.659] 0.620 [0.525, 0.703] 1.334 [1.168, 1.471]
touched_files_prior_bugfixes 0.708 [0.679, 0.735] 0.666 [0.617, 0.711] 0.781 [0.706, 0.826] 1.680 [1.546, 1.771]
           author_experience 0.462 [0.429, 0.497] 0.436 [0.400, 0.473] 0.457 [0.349, 0.458] 0.984 [0.769, 0.969]
     churn_touched_files_90d 0.727 [0.697, 0.754] 0.682 [0.621, 0.736] 0.748 [0.673, 0.811] 1.609 [1.490, 1.715]
              file_model_max 0.692 [0.654, 0.727] 0.655 [0.606, 0.701] 0.738 [0.684, 0.786] 1.588 [1.473, 1.711]
             file_model_mean 0.649 [0.609, 0.685] 0.613 [0.564, 0.659] 0.702 [0.635, 0.759] 1.509 [1.399, 1.627]
                      phase8 0.666 [0.633, 0.696] 0.581 [0.531, 0.625] 0.643 [0.557, 0.686] 1.384 [1.231, 1.452]
                         jit 0.721 [0.688, 0.752] 0.690 [0.640, 0.737] 0.767 [0.699, 0.815] 1.651 [1.525, 1.745]
```

Paired ROC-AUC Differences vs All Baselines (30-day block bootstrap, 2000 resamples, seed 0):

- `file_model_max vs size_baseline: diff +0.088, 95% CI [+0.041, +0.132] -> model better (blocks=645)`
- `file_model_max vs files_baseline: diff +0.112, 95% CI [+0.068, +0.151] -> model better (blocks=645)`
- `file_model_max vs max_file_nloc: diff -0.001, 95% CI [-0.040, +0.037] -> not significant (blocks=645)`
- `file_model_max vs max_file_ccn: diff +0.022, 95% CI [-0.019, +0.064] -> not significant (blocks=645)`
- `file_model_max vs touched_files_prior_bugfixes: diff -0.016, 95% CI [-0.048, +0.015] -> not significant (blocks=645)`
- `file_model_max vs author_experience: diff +0.230, 95% CI [+0.188, +0.273] -> model better (blocks=645)`
- `file_model_max vs churn_touched_files_90d: diff -0.035, 95% CI [-0.080, +0.009] -> not significant (blocks=645)`
- `file_model_mean vs size_baseline: diff +0.045, 95% CI [-0.004, +0.092] -> not significant (blocks=645)`
- `file_model_mean vs files_baseline: diff +0.069, 95% CI [+0.022, +0.112] -> model better (blocks=645)`
- `file_model_mean vs max_file_nloc: diff -0.044, 95% CI [-0.085, -0.005] -> model worse (blocks=645)`
- `file_model_mean vs max_file_ccn: diff -0.021, 95% CI [-0.063, +0.021] -> not significant (blocks=645)`
- `file_model_mean vs touched_files_prior_bugfixes: diff -0.059, 95% CI [-0.093, -0.027] -> model worse (blocks=645)`
- `file_model_mean vs author_experience: diff +0.187, 95% CI [+0.144, +0.231] -> model better (blocks=645)`
- `file_model_mean vs churn_touched_files_90d: diff -0.078, 95% CI [-0.125, -0.034] -> model worse (blocks=645)`
- `phase8 vs size_baseline: diff +0.062, 95% CI [+0.024, +0.097] -> model better (blocks=645)`
- `phase8 vs files_baseline: diff +0.086, 95% CI [+0.048, +0.120] -> model better (blocks=645)`
- `phase8 vs max_file_nloc: diff -0.027, 95% CI [-0.049, -0.004] -> model worse (blocks=645)`
- `phase8 vs max_file_ccn: diff -0.004, 95% CI [-0.023, +0.015] -> not significant (blocks=645)`
- `phase8 vs touched_files_prior_bugfixes: diff -0.042, 95% CI [-0.075, -0.012] -> model worse (blocks=645)`
- `phase8 vs author_experience: diff +0.204, 95% CI [+0.158, +0.247] -> model better (blocks=645)`
- `phase8 vs churn_touched_files_90d: diff -0.061, 95% CI [-0.099, -0.025] -> model worse (blocks=645)`
- `jit vs size_baseline: diff +0.117, 95% CI [+0.082, +0.154] -> model better (blocks=645)`
- `jit vs files_baseline: diff +0.141, 95% CI [+0.107, +0.174] -> model better (blocks=645)`
- `jit vs max_file_nloc: diff +0.028, 95% CI [-0.008, +0.065] -> not significant (blocks=645)`
- `jit vs max_file_ccn: diff +0.051, 95% CI [+0.015, +0.090] -> model better (blocks=645)`
- `jit vs touched_files_prior_bugfixes: diff +0.013, 95% CI [-0.018, +0.042] -> not significant (blocks=645)`
- `jit vs author_experience: diff +0.259, 95% CI [+0.214, +0.298] -> model better (blocks=645)`
- `jit vs churn_touched_files_90d: diff -0.006, 95% CI [-0.039, +0.027] -> not significant (blocks=645)`

## Pooled Results — Excluding Bug-Fix Commits (n=2029, positives=943)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.601 [0.572, 0.629] 0.547 [0.500, 0.598] 0.586 [0.519, 0.650] 1.261 [1.156, 1.367]
              files_baseline 0.584 [0.562, 0.607] 0.545 [0.507, 0.585] 0.665 [0.576, 0.694] 1.431 [1.256, 1.484]
               max_file_nloc 0.700 [0.667, 0.734] 0.647 [0.576, 0.717] 0.675 [0.577, 0.754] 1.452 [1.296, 1.579]
                max_file_ccn 0.675 [0.639, 0.711] 0.600 [0.534, 0.666] 0.611 [0.515, 0.700] 1.314 [1.155, 1.476]
touched_files_prior_bugfixes 0.712 [0.681, 0.744] 0.673 [0.620, 0.724] 0.803 [0.715, 0.850] 1.728 [1.564, 1.822]
           author_experience 0.457 [0.418, 0.494] 0.432 [0.392, 0.472] 0.438 [0.337, 0.450] 0.943 [0.740, 0.954]
     churn_touched_files_90d 0.739 [0.708, 0.769] 0.690 [0.623, 0.752] 0.756 [0.679, 0.821] 1.627 [1.496, 1.752]
              file_model_max 0.699 [0.657, 0.737] 0.669 [0.616, 0.721] 0.768 [0.697, 0.818] 1.653 [1.509, 1.781]
             file_model_mean 0.654 [0.611, 0.695] 0.621 [0.567, 0.677] 0.712 [0.631, 0.779] 1.532 [1.384, 1.658]
                      phase8 0.675 [0.642, 0.709] 0.588 [0.533, 0.642] 0.643 [0.558, 0.707] 1.383 [1.245, 1.496]
                         jit 0.731 [0.696, 0.764] 0.696 [0.641, 0.750] 0.761 [0.690, 0.819] 1.638 [1.514, 1.754]
```

Paired ROC-AUC Differences vs All Baselines (non-bugfix commits):

- `file_model_max vs size_baseline: diff +0.098, 95% CI [+0.047, +0.146] -> model better (blocks=594)`
- `file_model_max vs files_baseline: diff +0.115, 95% CI [+0.065, +0.161] -> model better (blocks=594)`
- `file_model_max vs max_file_nloc: diff -0.001, 95% CI [-0.047, +0.042] -> not significant (blocks=594)`
- `file_model_max vs max_file_ccn: diff +0.023, 95% CI [-0.025, +0.072] -> not significant (blocks=594)`
- `file_model_max vs touched_files_prior_bugfixes: diff -0.014, 95% CI [-0.048, +0.021] -> not significant (blocks=594)`
- `file_model_max vs author_experience: diff +0.242, 95% CI [+0.195, +0.290] -> model better (blocks=594)`
- `file_model_max vs churn_touched_files_90d: diff -0.040, 95% CI [-0.087, +0.006] -> not significant (blocks=594)`
- `file_model_mean vs size_baseline: diff +0.054, 95% CI [-0.002, +0.107] -> not significant (blocks=594)`
- `file_model_mean vs files_baseline: diff +0.070, 95% CI [+0.017, +0.122] -> model better (blocks=594)`
- `file_model_mean vs max_file_nloc: diff -0.046, 95% CI [-0.091, -0.002] -> model worse (blocks=594)`
- `file_model_mean vs max_file_ccn: diff -0.021, 95% CI [-0.070, +0.027] -> not significant (blocks=594)`
- `file_model_mean vs touched_files_prior_bugfixes: diff -0.058, 95% CI [-0.095, -0.021] -> model worse (blocks=594)`
- `file_model_mean vs author_experience: diff +0.198, 95% CI [+0.149, +0.246] -> model better (blocks=594)`
- `file_model_mean vs churn_touched_files_90d: diff -0.085, 95% CI [-0.133, -0.036] -> model worse (blocks=594)`
- `phase8 vs size_baseline: diff +0.075, 95% CI [+0.036, +0.115] -> model better (blocks=594)`
- `phase8 vs files_baseline: diff +0.091, 95% CI [+0.053, +0.129] -> model better (blocks=594)`
- `phase8 vs max_file_nloc: diff -0.025, 95% CI [-0.050, +0.001] -> not significant (blocks=594)`
- `phase8 vs max_file_ccn: diff -0.000, 95% CI [-0.019, +0.022] -> not significant (blocks=594)`
- `phase8 vs touched_files_prior_bugfixes: diff -0.037, 95% CI [-0.072, -0.002] -> model worse (blocks=594)`
- `phase8 vs author_experience: diff +0.219, 95% CI [+0.169, +0.269] -> model better (blocks=594)`
- `phase8 vs churn_touched_files_90d: diff -0.064, 95% CI [-0.100, -0.026] -> model worse (blocks=594)`
- `jit vs size_baseline: diff +0.130, 95% CI [+0.095, +0.167] -> model better (blocks=594)`
- `jit vs files_baseline: diff +0.147, 95% CI [+0.110, +0.183] -> model better (blocks=594)`
- `jit vs max_file_nloc: diff +0.031, 95% CI [-0.008, +0.069] -> not significant (blocks=594)`
- `jit vs max_file_ccn: diff +0.056, 95% CI [+0.014, +0.096] -> model better (blocks=594)`
- `jit vs touched_files_prior_bugfixes: diff +0.018, 95% CI [-0.014, +0.049] -> not significant (blocks=594)`
- `jit vs author_experience: diff +0.274, 95% CI [+0.226, +0.321] -> model better (blocks=594)`
- `jit vs churn_touched_files_90d: diff -0.008, 95% CI [-0.041, +0.024] -> not significant (blocks=594)`

## Per-Repo Point-Estimate Wins (Non-Gating)

```text
         scorer                     baseline repos_better                                      winning_repos
 file_model_max                size_baseline          4/7                       requests, rich, flask, click
 file_model_max               files_baseline          4/7                       requests, rich, flask, click
 file_model_max                max_file_nloc          3/7                              requests, rich, click
 file_model_max                 max_file_ccn          4/7                       requests, rich, flask, click
 file_model_max touched_files_prior_bugfixes          4/7                      requests, flask, click, httpx
 file_model_max            author_experience          7/7 requests, rich, flask, click, jinja, httpx, scrapy
 file_model_max      churn_touched_files_90d          3/7                             requests, flask, click
file_model_mean                size_baseline          4/7                       requests, rich, flask, click
file_model_mean               files_baseline          4/7                       requests, rich, flask, click
file_model_mean                max_file_nloc          2/7                                     requests, rich
file_model_mean                 max_file_ccn          3/7                              requests, rich, flask
file_model_mean touched_files_prior_bugfixes          0/7                                               none
file_model_mean            author_experience          7/7 requests, rich, flask, click, jinja, httpx, scrapy
file_model_mean      churn_touched_files_90d          2/7                                    requests, click
         phase8                size_baseline          5/7               requests, rich, flask, click, scrapy
         phase8               files_baseline          4/7                       requests, rich, flask, click
         phase8                max_file_nloc          0/7                                               none
         phase8                 max_file_ccn          1/7                                              flask
         phase8 touched_files_prior_bugfixes          2/7                                       jinja, httpx
         phase8            author_experience          7/7 requests, rich, flask, click, jinja, httpx, scrapy
         phase8      churn_touched_files_90d          0/7                                               none
            jit                size_baseline          6/7        requests, rich, flask, click, jinja, scrapy
            jit               files_baseline          6/7        requests, rich, flask, click, jinja, scrapy
            jit                max_file_nloc          5/7               requests, rich, flask, jinja, scrapy
            jit                 max_file_ccn          5/7               requests, rich, flask, jinja, scrapy
            jit touched_files_prior_bugfixes          5/7              requests, flask, jinja, httpx, scrapy
            jit            author_experience          7/7 requests, rich, flask, click, jinja, httpx, scrapy
            jit      churn_touched_files_90d          3/7                             requests, flask, jinja
```

## Level Analysis — `jit` (Heuristic Percentile Cut-offs: High >= 90th, Medium >= 70th, Low < 70th)

> **Note:** Level cut-offs (`>= 90th`, `>= 70th`, `< 70th` of each repository's backtest score distribution) are **heuristic** regardless of the scorer's validation status.

```text
   scope      n_H/M/L            High_rate          Medium_rate             Low_rate       High/Low_ratio
  POOLED 264/516/1799 0.750 [0.670, 0.817] 0.659 [0.593, 0.716] 0.367 [0.332, 0.404] 2.041 [1.790, 2.320]
requests    41/80/279 0.780 [0.571, 0.939] 0.825 [0.725, 0.912] 0.473 [0.398, 0.551] 1.650 [1.178, 2.132]
    rich    41/80/279 0.878 [0.720, 1.000] 0.762 [0.500, 0.900] 0.391 [0.256, 0.500] 2.247 [1.640, 3.502]
   flask    41/80/279 0.854 [0.706, 0.958] 0.637 [0.500, 0.764] 0.387 [0.320, 0.452] 2.205 [1.814, 2.665]
   click    41/80/279 0.756 [0.487, 0.974] 0.725 [0.551, 0.853] 0.441 [0.328, 0.545] 1.715 [1.167, 2.396]
   jinja    41/80/279 0.683 [0.480, 0.862] 0.562 [0.398, 0.702] 0.297 [0.201, 0.394] 2.296 [1.681, 3.386]
   httpx    18/36/125 0.333 [0.100, 0.600] 0.500 [0.317, 0.680] 0.232 [0.153, 0.317] 1.437 [0.435, 2.738]
  scrapy    41/80/279 0.732 [0.600, 0.871] 0.512 [0.400, 0.629] 0.276 [0.222, 0.331] 2.651 [2.047, 3.458]
```

## Repo: `requests` (`status=ok`)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.596 [0.530, 0.657] 0.648 [0.565, 0.734] 0.688 [0.541, 0.782] 1.196 [0.984, 1.324]
              files_baseline 0.549 [0.514, 0.584] 0.618 [0.550, 0.685] 0.787 [0.554, 0.802] 1.370 [0.985, 1.396]
               max_file_nloc 0.705 [0.638, 0.762] 0.695 [0.615, 0.774] 0.713 [0.564, 0.825] 1.239 [1.007, 1.454]
                max_file_ccn 0.699 [0.631, 0.758] 0.697 [0.624, 0.770] 0.738 [0.608, 0.824] 1.283 [1.058, 1.466]
touched_files_prior_bugfixes 0.741 [0.683, 0.800] 0.754 [0.677, 0.833] 0.800 [0.682, 0.911] 1.391 [1.205, 1.583]
           author_experience 0.494 [0.435, 0.549] 0.563 [0.493, 0.641] 0.662 [0.410, 0.642] 1.152 [0.753, 1.085]
     churn_touched_files_90d 0.698 [0.636, 0.759] 0.724 [0.636, 0.806] 0.775 [0.646, 0.877] 1.348 [1.176, 1.494]
              file_model_max 0.747 [0.690, 0.803] 0.739 [0.657, 0.826] 0.775 [0.639, 0.891] 1.348 [1.155, 1.523]
             file_model_mean 0.731 [0.674, 0.789] 0.723 [0.640, 0.815] 0.738 [0.620, 0.855] 1.283 [1.105, 1.480]
                      phase8 0.691 [0.630, 0.747] 0.691 [0.620, 0.763] 0.762 [0.598, 0.827] 1.326 [1.057, 1.447]
                         jit 0.757 [0.696, 0.813] 0.779 [0.694, 0.858] 0.800 [0.690, 0.913] 1.391 [1.196, 1.606]
```

## Repo: `rich` (`status=ok`)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.594 [0.524, 0.656] 0.574 [0.437, 0.699] 0.625 [0.427, 0.769] 1.214 [0.950, 1.435]
              files_baseline 0.555 [0.512, 0.602] 0.556 [0.443, 0.650] 0.675 [0.466, 0.781] 1.311 [0.989, 1.546]
               max_file_nloc 0.677 [0.565, 0.788] 0.638 [0.480, 0.798] 0.825 [0.500, 0.950] 1.602 [1.051, 1.923]
                max_file_ccn 0.650 [0.541, 0.766] 0.629 [0.501, 0.751] 0.487 [0.308, 0.658] 0.947 [0.652, 1.269]
touched_files_prior_bugfixes 0.752 [0.674, 0.831] 0.762 [0.617, 0.853] 0.863 [0.655, 1.000] 1.675 [1.338, 2.090]
           author_experience 0.455 [0.358, 0.554] 0.461 [0.339, 0.561] 0.375 [0.226, 0.468] 0.728 [0.480, 0.915]
     churn_touched_files_90d 0.831 [0.760, 0.887] 0.806 [0.660, 0.904] 0.900 [0.661, 0.976] 1.748 [1.416, 2.058]
              file_model_max 0.724 [0.607, 0.829] 0.727 [0.587, 0.828] 0.800 [0.632, 0.889] 1.553 [1.220, 1.942]
             file_model_mean 0.705 [0.581, 0.808] 0.721 [0.580, 0.815] 0.863 [0.647, 0.915] 1.675 [1.337, 1.961]
                      phase8 0.641 [0.529, 0.743] 0.607 [0.468, 0.727] 0.863 [0.417, 0.806] 1.675 [0.899, 1.568]
                         jit 0.737 [0.615, 0.851] 0.762 [0.594, 0.874] 0.825 [0.593, 0.962] 1.602 [1.269, 2.027]
```

## Repo: `flask` (`status=ok`)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.634 [0.581, 0.688] 0.605 [0.510, 0.698] 0.637 [0.514, 0.769] 1.314 [1.133, 1.538]
              files_baseline 0.641 [0.597, 0.680] 0.627 [0.543, 0.694] 0.750 [0.651, 0.875] 1.546 [1.411, 1.801]
               max_file_nloc 0.765 [0.710, 0.817] 0.735 [0.648, 0.810] 0.800 [0.684, 0.898] 1.649 [1.450, 1.895]
                max_file_ccn 0.633 [0.567, 0.696] 0.578 [0.488, 0.669] 0.600 [0.458, 0.728] 1.237 [1.010, 1.478]
touched_files_prior_bugfixes 0.711 [0.646, 0.771] 0.672 [0.567, 0.764] 0.750 [0.597, 0.878] 1.546 [1.327, 1.766]
           author_experience 0.497 [0.435, 0.559] 0.477 [0.388, 0.560] 0.487 [0.316, 0.566] 1.005 [0.675, 1.176]
     churn_touched_files_90d 0.742 [0.679, 0.800] 0.731 [0.634, 0.810] 0.812 [0.681, 0.917] 1.675 [1.478, 1.924]
              file_model_max 0.747 [0.680, 0.810] 0.702 [0.606, 0.794] 0.738 [0.623, 0.862] 1.521 [1.329, 1.776]
             file_model_mean 0.687 [0.618, 0.753] 0.639 [0.548, 0.736] 0.688 [0.543, 0.795] 1.418 [1.170, 1.628]
                      phase8 0.703 [0.646, 0.754] 0.626 [0.529, 0.711] 0.713 [0.539, 0.790] 1.469 [1.186, 1.602]
                         jit 0.769 [0.714, 0.820] 0.737 [0.625, 0.822] 0.762 [0.600, 0.910] 1.572 [1.352, 1.801]
```

## Repo: `click` (`status=ok`)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.580 [0.507, 0.648] 0.586 [0.455, 0.722] 0.575 [0.407, 0.750] 1.085 [0.873, 1.319]
              files_baseline 0.536 [0.491, 0.583] 0.545 [0.441, 0.663] 0.562 [0.459, 0.756] 1.061 [0.949, 1.371]
               max_file_nloc 0.709 [0.626, 0.791] 0.763 [0.632, 0.862] 0.863 [0.676, 0.987] 1.627 [1.325, 1.986]
                max_file_ccn 0.700 [0.623, 0.779] 0.749 [0.627, 0.845] 0.850 [0.688, 0.988] 1.604 [1.330, 1.975]
touched_files_prior_bugfixes 0.710 [0.632, 0.781] 0.726 [0.605, 0.826] 0.812 [0.686, 0.950] 1.533 [1.355, 1.896]
           author_experience 0.461 [0.397, 0.526] 0.500 [0.394, 0.605] 0.312 [0.307, 0.635] 0.590 [0.623, 1.163]
     churn_touched_files_90d 0.637 [0.545, 0.725] 0.631 [0.470, 0.794] 0.700 [0.427, 0.905] 1.321 [0.912, 1.617]
              file_model_max 0.721 [0.651, 0.786] 0.778 [0.670, 0.856] 0.875 [0.785, 0.988] 1.651 [1.446, 2.037]
             file_model_mean 0.690 [0.617, 0.756] 0.742 [0.623, 0.826] 0.850 [0.653, 0.938] 1.604 [1.323, 1.876]
                      phase8 0.603 [0.541, 0.664] 0.594 [0.479, 0.704] 0.512 [0.455, 0.793] 0.967 [0.938, 1.467]
                         jit 0.617 [0.517, 0.704] 0.676 [0.521, 0.810] 0.825 [0.616, 0.954] 1.557 [1.278, 1.834]
```

## Repo: `jinja` (`status=ok`)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.676 [0.618, 0.739] 0.561 [0.438, 0.685] 0.625 [0.440, 0.762] 1.603 [1.300, 1.938]
              files_baseline 0.651 [0.610, 0.702] 0.566 [0.474, 0.645] 0.675 [0.512, 0.784] 1.731 [1.377, 2.113]
               max_file_nloc 0.698 [0.609, 0.760] 0.578 [0.418, 0.712] 0.750 [0.424, 0.854] 1.923 [1.343, 2.127]
                max_file_ccn 0.669 [0.565, 0.741] 0.569 [0.372, 0.726] 0.650 [0.382, 0.875] 1.667 [1.221, 1.996]
touched_files_prior_bugfixes 0.634 [0.539, 0.724] 0.523 [0.390, 0.630] 0.588 [0.369, 0.750] 1.506 [1.074, 1.928]
           author_experience 0.354 [0.270, 0.458] 0.310 [0.235, 0.389] 0.237 [0.153, 0.341] 0.609 [0.397, 0.930]
     churn_touched_files_90d 0.709 [0.612, 0.775] 0.642 [0.476, 0.748] 0.688 [0.444, 0.822] 1.763 [1.321, 2.125]
              file_model_max 0.583 [0.469, 0.706] 0.514 [0.346, 0.644] 0.550 [0.348, 0.733] 1.410 [0.965, 1.969]
             file_model_mean 0.507 [0.400, 0.625] 0.432 [0.290, 0.552] 0.375 [0.210, 0.577] 0.962 [0.606, 1.512]
                      phase8 0.639 [0.565, 0.704] 0.476 [0.340, 0.591] 0.562 [0.319, 0.658] 1.442 [0.930, 1.651]
                         jit 0.715 [0.656, 0.764] 0.609 [0.475, 0.715] 0.637 [0.466, 0.765] 1.635 [1.317, 2.003]
```

## Repo: `httpx` (`status=ok`)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.668 [0.571, 0.754] 0.449 [0.301, 0.614] 0.444 [0.289, 0.636] 1.501 [1.141, 2.116]
              files_baseline 0.636 [0.536, 0.720] 0.466 [0.333, 0.591] 0.528 [0.308, 0.694] 1.782 [1.202, 2.271]
               max_file_nloc 0.674 [0.577, 0.759] 0.431 [0.307, 0.604] 0.472 [0.280, 0.667] 1.595 [1.039, 2.232]
                max_file_ccn 0.702 [0.606, 0.805] 0.437 [0.319, 0.596] 0.417 [0.257, 0.643] 1.407 [0.897, 2.222]
touched_files_prior_bugfixes 0.544 [0.454, 0.622] 0.346 [0.240, 0.460] 0.361 [0.184, 0.528] 1.220 [0.688, 1.696]
           author_experience 0.432 [0.336, 0.527] 0.263 [0.186, 0.358] 0.222 [0.075, 0.389] 0.751 [0.285, 1.274]
     churn_touched_files_90d 0.699 [0.617, 0.775] 0.495 [0.368, 0.613] 0.472 [0.243, 0.643] 1.595 [0.942, 2.121]
              file_model_max 0.594 [0.502, 0.689] 0.373 [0.253, 0.538] 0.361 [0.162, 0.568] 1.220 [0.644, 1.794]
             file_model_mean 0.535 [0.436, 0.645] 0.326 [0.214, 0.500] 0.306 [0.083, 0.485] 1.032 [0.330, 1.549]
                      phase8 0.620 [0.521, 0.729] 0.373 [0.259, 0.523] 0.417 [0.237, 0.639] 1.407 [0.889, 2.174]
                         jit 0.629 [0.518, 0.739] 0.405 [0.278, 0.575] 0.500 [0.276, 0.690] 1.689 [1.041, 2.221]
```

## Repo: `scrapy` (`status=ok`)

```text
                      scorer              ROC-AUC               PR-AUC                P@20%             lift@20%
               size_baseline 0.608 [0.554, 0.662] 0.472 [0.403, 0.559] 0.575 [0.455, 0.659] 1.554 [1.283, 1.738]
              files_baseline 0.619 [0.572, 0.670] 0.502 [0.439, 0.573] 0.600 [0.476, 0.690] 1.622 [1.301, 1.875]
               max_file_nloc 0.681 [0.626, 0.738] 0.541 [0.462, 0.639] 0.550 [0.437, 0.675] 1.486 [1.210, 1.816]
                max_file_ccn 0.635 [0.577, 0.689] 0.483 [0.408, 0.571] 0.562 [0.421, 0.654] 1.520 [1.172, 1.727]
touched_files_prior_bugfixes 0.649 [0.597, 0.703] 0.504 [0.433, 0.586] 0.588 [0.467, 0.696] 1.588 [1.289, 1.858]
           author_experience 0.482 [0.424, 0.544] 0.349 [0.296, 0.415] 0.312 [0.203, 0.415] 0.845 [0.571, 1.073]
     churn_touched_files_90d 0.723 [0.670, 0.775] 0.629 [0.544, 0.713] 0.662 [0.544, 0.776] 1.791 [1.544, 2.063]
              file_model_max 0.574 [0.512, 0.642] 0.453 [0.389, 0.540] 0.463 [0.365, 0.581] 1.250 [1.000, 1.580]
             file_model_mean 0.492 [0.434, 0.548] 0.378 [0.327, 0.448] 0.338 [0.247, 0.453] 0.912 [0.689, 1.210]
                      phase8 0.614 [0.558, 0.672] 0.463 [0.402, 0.534] 0.550 [0.461, 0.671] 1.486 [1.271, 1.811]
                         jit 0.718 [0.668, 0.767] 0.611 [0.534, 0.699] 0.675 [0.545, 0.787] 1.824 [1.533, 2.059]
```

PR scorer shipped: jit, status: partially validated (did not beat: max_file_nloc, touched_files_prior_bugfixes, churn_touched_files_90d)
