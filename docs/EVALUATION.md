# GitRisk — Evaluation Protocol & Pre-Registered Readings

> Written **before** running the corresponding evaluation experiments. Results must be reported verbatim according to these decision rules without post-hoc changes to features, model architecture, hyperparameters, or label definitions.

## 1. Label Definitions & Audit Evidence

- **Broad defect label (`label`):** `1` iff a non-merge, non-mass (`<= MAX_FILES_PER_COMMIT = 50`) commit touches the file strictly inside `[cutoff, cutoff + 90 days)`, its subject (or first 3 lines of message) matches `BUG_PATTERN`, and its subject does not match `EXCLUDE_PATTERN` (docs, lint, typo, CI, revert, merge, bump).
  - *Known precision/noise:* Unlabelled random audit sample saved in `data/reports/audit_requests.txt` (30 broad positives, 30 negatives; 4 of 30 positives matched via message body). Qualitative inspection motivated adding issue-linked strict labels to test robustness against keyword noise.
- **Strict issue-linked label (`label_strict`):** `1` iff BOTH `is_bug_fix(message)` is `True` AND the full message (subject and body) matches `ISSUE_LINK` (closing keyword directly followed by an issue reference such as `#123`, `gh-45`, `owner/repo#12`, or GitHub `/issues/N` URL, excluding bare squash-merge PR numbers `(#N)`).
  - *Audit sample & precision gate:* 30 random `label_strict` commits (`--seed 7`) are exported in `data/reports/audit_strict_requests.txt` and `data/reports/audit_strict_flask.txt` for manual inspection against a pre-registered `>= 90%` precision gate (manual grading is left to the human reviewer rather than self-graded).

## 2. Time Windows & Purge Rule

- **Sliding-window design:** `LOOKBACK = 180` days (`[cutoff - 180d, cutoff)` for commit/churn/author/bug-fix history), `WINDOW = 90` days (`[cutoff, cutoff + 90d)` for post-cutoff outcome labels), `STEP = 90` days between consecutive evaluation cutoffs.
- **Strict causal boundary:** All features, complexity blobs, and author history for a cutoff `T` use commits strictly before `T` (`commit_date < T`). All file complexity values come from the snapshot commit `git rev-list -1 --before=<T> HEAD`.
- **Purge rule:** Any training cutoff or training commit whose 90-day future outcome window overlaps the test period (`train_cutoff + 90 days > first_test_cutoff` for cutoff models, or `train_commit_date + 90 days >= test_cutoff_start` for commit-level JIT models) is excluded before fitting. In Leave-One-Repo-Out (`pooled.py`), cross-repo training rows satisfy `other_cutoff < first_test_cutoff` and own-history rows obey the 90-day purge.

## 3. Holdout Sufficiency Rule (Phase 10A)

- Constants: `MIN_TEST_CUTOFFS = 8`, `MIN_TEST_POSITIVES = 30`, `MAX_TEST_FRACTION = 0.40`.
- Auto holdout selects the smallest trailing `k` cutoffs achieving `k >= 8` and `positives >= 30`, capped at `floor(0.40 * total_cutoffs)`. If the 40% cap prevents meeting either minimum, the repo is marked `status = insufficient` and excluded from primary macro averages and pooled comparisons (though both `status=ok` and all-repo aggregates are reported for transparency).
- Single-class cutoffs count toward `test_cutoffs` and return `NaN` for ranking metrics requiring two classes; only two-class cutoffs count toward `valid_cutoffs`. Paired per-cutoff comparisons are suppressed as `insufficient (n=<valid_cutoffs>)` whenever `valid_cutoffs < 8`.

## 4. Baselines & Scorers

- **File-level baselines & models:** `random`, `nloc_only`, `churn_only`, `max_ccn_only`, `prior_bugfixes`, `churn_density` (`churn_per_nloc`), `logistic_regression` (`SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler`), `xgboost`, `xgboost_small`, `xgboost_mono` (monotone non-decreasing constraints on size/churn/complexity/bugfix features; drops `file_age_days` in pooled & live API scoring).
- **PR / commit-level baselines & scorers:** `S0 size_baseline` (`lines_added + lines_deleted`), `S1 files_baseline` (`n_files`), `B1 max_file_nloc`, `B2 max_file_ccn`, `B3 touched_files_prior_bugfixes`, `B4 author_experience` (`-author_prior_commits`), `B5 churn_touched_files_90d`, `S2 file_model_max`, `S3 file_model_mean`, `S4 phase8`, `S5 jit` (`xgboost_small` commit classifier).

## 5. Metrics & Uncertainty Intervals

- **Metrics:** `ROC-AUC`, `PR-AUC`, `precision@k` (`P@3`, `P@5`, `P@10%`, `P@20%`), `recall@10%`, `lift@k` (`lift@10%`, `lift@20%`), and `recall@20%LOC` (effort-aware recall at 20% NLOC). Accuracy and uncalibrated class-weighted probabilities are never used for evaluation or display.
- **Confidence intervals:**
  - *Walk-forward cutoff bootstrap:* resamples evaluation cutoffs with replacement (`2000` iterations in `train.py`/`evaluate.py`, `1000` cutoff-cluster draws in `pooled.py`).
  - *Paired cutoff bootstrap (`paired_bootstrap_diff`):* resamples shared valid cutoffs simultaneously for both models (`2000` iterations, `seed = 0`); reports `model better` (`ci_low > 0`), `model worse` (`ci_high < 0`), or `not significant` (CI includes `0`).
  - *30-day block bootstrap (PR backtest):* resamples contiguous 30-day commit blocks (`2000` iterations, `seed = 0`) simultaneously across all baselines, scorers, and level outcome rates to account for intra-month commit correlation.

## 6. Sanity Checks (What Each Proves and Does Not Prove)

- **Label-permutation null check (30 shuffles):** Shuffles `label` in training while evaluating on real untouched test rows.
  - *Proves:* Whether the trained model extracts signal above shuffled-prior baselines on that split.
  - *Does not prove:* Absence of subtle non-label confounding, causal validity of features, or external generalization (and yields low power when held-out test sets have few positives).
- **Split-integrity check (30 shuffles):** Replaces BOTH train and test labels with independent random `0/1` draws and fits the classifier.
  - *Proves:* Mean test ROC-AUC remains near `0.50` (`PASS` if `|mean - 0.50| <= 0.10`), ruling out feature-to-target leakage, test-row duplication into training, or constant-prediction artifacts in the split harness.
  - *Does not prove:* Predictive usefulness, label accuracy, or signal beyond code size.

## 7. Pre-Registered Experiment Rules

### Phase 10B — Strict Issue-Linked Labels (`label_strict`)

- Conditions: **A** (`label_strict -> label_strict`) and **B** (`label -> label_strict`) on repos meeting `valid_cutoffs >= 8` and `strict_positives >= 30`; paired comparisons `xgboost_small vs nloc_only` and `logistic_regression vs nloc_only`.
- Reading rule: An interval excluding `0` in favour of the model is reported on strict labels only; an interval including `0` is reported `not significant` with zero post-hoc tuning.

### Phase 10B-2 — Exploratory Strict Walk-Forward

- Same walk-forward evaluation and `strict_positives >= 30`, `valid_cutoffs >= 8` gate on older history (Conditions **A** and **B**). Intervals excluding `0` are reported strictly as exploratory findings (or `model worse` when `ci_high < 0`), preserving the primary Phase 10B `insufficient` held-out tail verdict.

### Phase 10C & Amendment A1 — PR Risk & JIT Backtest

- **Unit & outcome:** One non-merge commit touching eligible Python source files (up to `400` commits/repo stratified by month; commits within 90 days of repo tip dropped). Outcome `y = 1` iff **a later bug-fix commit touches one of the same files within 90 days** (never claiming that the evaluated commit itself introduced a defect).
- **Ship Rule v2 (Amendment A1):** Model-based scorer ships as `validated` only if its pooled all-commits 30-day block-bootstrap ROC-AUC interval has `ci_low > 0` against **every** baseline in `{S0 size_baseline, S1 files_baseline, B1 max_file_nloc, B2 max_file_ccn, B3 touched_files_prior_bugfixes, B4 author_experience, B5 churn_touched_files_90d}`. If it beats `S0` and `S1` (`ci_low > 0`) but misses one or more `B1..B5`, status is `partially validated` and every unbeaten baseline is listed (`jit` shipped as `partially validated`, did not beat `max_file_nloc`, `touched_files_prior_bugfixes`, `churn_touched_files_90d`). Otherwise `size_baseline` ships as `heuristic`.
- **Level cut-offs:** Percentile bands (`High >= 90th`, `Medium >= 70th`, `Low < 70th` of repo backtest scores) remain **heuristic** regardless of scorer status.

## 8. CHANGE CHECKLIST

- **If features or labels change:**
  1. Bump `FEATURE_SCHEMA_VERSION` in `backend/pipeline/features.py`.
  2. Clean caches: `python -m backend.pipeline.dataset clean-cache <repo> --yes` for every repo.
  3. Rebuild datasets (`python -m backend.pipeline.dataset pool`).
  4. Rerun every evaluation report (`train.py`, `pooled.py`, `strict-retest`, `strict-walkforward`, `backtest` v1 & v2).
  5. Regenerate and validate synchronized docs: `python scripts/make_results.py` then `python scripts/check_results.py`.
- **If the miner changes:**
  1. Run `python -m backend.pipeline.dataset compare <old_csv> <new_csv>` against the previous CSV and explain every difference.
- **If a metric function changes:**
  1. Update `tests/fixtures/metrics_fixture.csv` and the stored expected values in `tests/test_golden_pipeline.py` on purpose and state why in the commit message.

## 9. Heuristic Fallback Score (Live Product Only)

- When a repository is eligible (`>= 30` days and `>= 20` commits) but has fewer than `MIN_MODEL_DAYS` of history (`LOOKBACK + (MIN_CUTOFFS - 1) * STEP + WINDOW`), or ends with too few positive labels / usable variation after mining, the web service ranks files at `HEAD` using the unweighted mean of within-repo percentile ranks over `nloc`, `max_ccn`, `churn_last_90d`, `n_commits`, and `prior_bugfixes` (when non-constant).
- **Status:** model-free; each single-signal baseline was evaluated in our study, the combination was not; no claims are made for it.
