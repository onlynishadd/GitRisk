# GitRisk

[![CI](https://github.com/onlynishadd/GitRisk/actions/workflows/ci.yml/badge.svg)](https://github.com/onlynishadd/GitRisk/actions/workflows/ci.yml)

Time-ordered defect-risk ranking with SHAP explanations and pull-request triage for Python repositories, evaluated against strong size and churn baselines. File-level models tie those baselines; the PR scorer is partially validated.

> **TODO (Demo GIF):** Record and embed an end-to-end walkthrough GIF of repository submission, live stage polling, and interactive file inspection.

## What It Does

- **Mines repository history cleanly:** Extracts commit churn, author concentration, co-change coupling, and complexity metrics (`lizard`) in a single-pass `git log` / blob-SHA SQLite cache pipeline without ever touching post-cutoff commits (replacing the previous PyDriller pipeline, kept behind `--legacy`).
- **Trains per-repository models strictly in time order:** Evaluates XGBoost and linear baselines using sliding lookback/prediction windows with future-window purging so no future bug fix leaks into training.
- **Explains file rankings without raw probability illusions:** Ranks files by within-repository risk percentile (`high` / `medium` / `low`), paired with TreeSHAP feature contributions and complexity-flagged functions to review.
- **Triages pull requests via CLI, API, and GitHub Action:** Scores changed files and touched functions at `base...head` using the commit-level JIT scorer; the reusable GitHub Action posts one pull-request comment and updates it in place on every new commit; verified in a live run on a fork of psf/requests.
- **Locks every empirical claim to tested JSON artifacts:** Synchronizes summary tables and claim links directly from reproducible evaluation runs via `scripts/make_results.py` and `scripts/check_results.py`.

## Screenshots

- **TODO (Dashboard Screenshot):** Capture the React dashboard showing the risk percentile table, level badges, SHAP reasons, and function breakdown panel.
![GitRisk pull request comment](docs/images/pr-comment.png)

## Results

> Generated automatically from `docs/results/*.json` by `python scripts/make_results.py` and verified by `python scripts/check_results.py`. Full tables are in [docs/RESULTS.md](docs/RESULTS.md) and claim audits are in [docs/CLAIMS.md](docs/CLAIMS.md).

<!-- RESULTS:START -->
_Schema v5 (`label_config_hash=e91849e8`) — all metrics rounded to 3 decimals._

### File-Level & Cross-Repo Defect Models

| Study / Model | Metric | Value (95% CI) | Comparison vs Baseline | Diff (95% CI) | Direction |
| --- | --- | --- | --- | --- | --- |
| `requests` (`xgboost_small`, no `file_age_days`) | ROC-AUC | 0.842 [0.793, 0.886] | `xgboost_small (no file_age_days) vs nloc_only` | -0.012 [-0.035, +0.010] | **not significant** |
| `requests` (`xgboost_small`, no `file_age_days`) | ROC-AUC | 0.842 [0.793, 0.886] | `xgboost_small (no file_age_days) vs random` | +0.407 [+0.327, +0.490] | **model better** |
| `rich` (`xgboost_small`, no `file_age_days`) | ROC-AUC | 0.799 [0.756, 0.843] | `xgboost_small (no file_age_days) vs nloc_only` | -0.022 [-0.076, +0.032] | **not significant** |
| `rich` (`xgboost_small`, no `file_age_days`) | ROC-AUC | 0.799 [0.756, 0.843] | `xgboost_small (no file_age_days) vs random` | +0.235 [+0.128, +0.332] | **model better** |
| `pooled (repos with status ok only, n=5)` (`per_repo_xgboost_small`) | Macro ROC-AUC | 0.729 | `per_repo_xgboost_small vs random` | +0.291 [+0.219, +0.362] | **model better** |
| `pooled (repos with status ok only, n=5)` (`per_repo_xgboost_small`) | Macro ROC-AUC | 0.729 | `per_repo_xgboost_small vs nloc_only` | -0.017 [-0.050, +0.014] | **not significant** |
| `pooled (repos with status ok only, n=5)` (`pooled_xgboost`) | Macro ROC-AUC | 0.696 | `pooled xgboost vs nloc_only` | -0.040 [-0.079, +0.010] | **not significant** |
| `pooled (repos with status ok only, n=5)` (`pooled_logistic`) | Macro ROC-AUC | 0.716 | `pooled logistic vs nloc_only` | -0.029 [-0.058, -0.001] | **model worse** |
| `pooled (repos with status ok only, n=5)` (`pooled_xgboost`) | Macro ROC-AUC | 0.696 | `pooled xgboost vs per-repo xgboost` | +0.030 [-0.028, +0.085] | **not significant** |
| `pooled (all 7 repos including insufficient ones)` (`per_repo_xgboost_small`) | Macro ROC-AUC | 0.727 | `per_repo_xgboost_small vs random` | +0.298 [+0.232, +0.363] | **model better** |
| `pooled (all 7 repos including insufficient ones)` (`per_repo_xgboost_small`) | Macro ROC-AUC | 0.727 | `per_repo_xgboost_small vs nloc_only` | -0.021 [-0.052, +0.009] | **not significant** |
| `pooled (all 7 repos including insufficient ones)` (`pooled_xgboost`) | Macro ROC-AUC | 0.686 | `pooled xgboost vs nloc_only` | -0.110 [-0.173, -0.051] | **model worse** |
| `pooled (all 7 repos including insufficient ones)` (`pooled_logistic`) | Macro ROC-AUC | 0.726 | `pooled logistic vs nloc_only` | -0.038 [-0.069, -0.011] | **model worse** |
| `pooled (all 7 repos including insufficient ones)` (`pooled_xgboost`) | Macro ROC-AUC | 0.686 | `pooled xgboost vs per-repo xgboost` | -0.046 [-0.120, +0.022] | **not significant** |
| `strict` (10B tail, ok=0) | ROC-AUC | insufficient | `xgboost_small vs nloc_only` | — | **not tested (insufficient)** |
| `strict_walkforward` (10B-2 Cond A, exploratory, older history) | Macro ROC-AUC | 0.674 [0.624, 0.726] | `xgboost_small vs nloc_only` | -0.089 [-0.129, -0.050] | **model worse** |

### Pull Request / Commit Backtest (`v2`, 7 Repositories)

- **Shipped PR scorer:** `jit` | **Status:** `partially validated` (did not beat: `max_file_nloc, touched_files_prior_bugfixes, churn_touched_files_90d`)
- **Pooled ROC-AUC / PR-AUC:** `0.721 [0.688, 0.752]` / `0.690 [0.640, 0.737]`
- **Heuristic Percentile Levels (`High >= 90th`, `Low < 70th`):** High rate `0.750 [0.670, 0.817]` vs Low rate `0.367 [0.332, 0.404]` | **High/Low ratio:** `2.041 [1.790, 2.320]`

| Baseline Compared (`jit`) | Mean Diff ROC-AUC | 95% CI | Direction |
| --- | ---: | --- | --- |
| `size_baseline` | +0.117 | [+0.082, +0.154] | **model better** |
| `files_baseline` | +0.141 | [+0.107, +0.174] | **model better** |
| `max_file_nloc` | +0.028 | [-0.008, +0.065] | **not significant** |
| `max_file_ccn` | +0.051 | [+0.015, +0.090] | **model better** |
| `touched_files_prior_bugfixes` | +0.013 | [-0.018, +0.042] | **not significant** |
| `author_experience` | +0.259 | [+0.214, +0.298] | **excluded: baseline below chance** |
| `churn_touched_files_90d` | -0.006 | [-0.039, +0.027] | **not significant** |

> Note: `author_experience` alone scores below chance (ROC-AUC `0.462 [0.429, 0.497]`, opposite to the classic direction), so rows against it are marked `excluded: baseline below chance`.

### Dataset Mining Throughput (7 Repositories, Cold Build)

- **Cold build time (after `clean-cache`):** mean `78.116 s` | max `255.734 s` across `22522` rows (replaces the previous PyDriller pipeline, kept behind `--legacy`).

| Repo | Rows | Cutoffs | Positives | Cold Build (s) |
| --- | ---: | ---: | ---: | ---: |
| `requests` | 1003 | 62 | 173 | 26.484 |
| `rich` | 2014 | 26 | 235 | 64.406 |
| `flask` | 1944 | 65 | 220 | 66.266 |
| `click` | 789 | 48 | 160 | 27.453 |
| `jinja` | 2486 | 72 | 275 | 69.000 |
| `httpx` | 674 | 29 | 92 | 37.468 |
| `scrapy` | 13612 | 69 | 910 | 255.734 |
<!-- RESULTS:END -->

## What We Learned

- **The file-level model ties a lines-of-code baseline on broad keyword labels:** Per-repository defect models beat random ranking, yet across paired cutoff comparisons their discrimination is statistically indistinguishable from ranking files by source lines alone ([C1](docs/CLAIMS.md), [C2](docs/CLAIMS.md), [C8](docs/CLAIMS.md)).
- **A pooled cross-repo model does not transfer:** Training a single classifier across repositories did not beat per-repository models or size baselines, and it performed at chance on `requests` when file age was included ([C3](docs/CLAIMS.md), [C14](docs/CLAIMS.md)).
- **Cleaner issue-linked labels did not help the model (exploratory, older history):** Restricting targets to commits with explicit issue-closing links left held-out tails underpowered to evaluate, and an exploratory walk-forward run on older history showed the tree model underperforming lines of code ([C6](docs/CLAIMS.md), [C7](docs/CLAIMS.md)).
- **The PR scorer is partially validated, and High-level PRs are followed by same-file fixes about twice as often as Low-level ones, with heuristic cut-offs:** The commit-level JIT scorer beats commit-level line-count, file-count, and maximum-complexity baselines while tying maximum file size, prior file bug fixes, and recent touched-file churn; its percentile-band levels remain heuristic triage cut-offs ([C9](docs/CLAIMS.md), [C10](docs/CLAIMS.md), [C11](docs/CLAIMS.md)).

## What GitRisk Can Analyze

Public-mode prechecks classify repositories into three tiers before cloning:

| Tier | Thresholds | Output |
| --- | --- | --- |
| **Model** | Public Python repo (`>= 30%` Python bytes), `<= 100 MB`, `>= 20` commits, history span `>= 900` days (`LOOKBACK + (MIN_CUTOFFS - 1) * STEP + WINDOW`) with enough labeled cutoffs | Walk-forward `xgboost_small` model trained on repo history + SHAP explanations + function hotspots |
| **Heuristic** | Public Python repo (`>= 30%` Python bytes), `<= 100 MB`, `>= 20` commits, `30–899` days history (or model fallback when post-mining labels/variation are insufficient) | Unweighted percentile-rank score across `nloc`, `max_ccn`, 90d churn, 180d commits, and prior bug fixes at `HEAD` (model-free, explicitly labeled) |
| **Unsupported** | Missing/private (`not_found`), `< 30%` Python (`not_python`), `> 100 MB` (`too_large`), or `< 20` commits / `< 30` days (`empty`) | Instant HTTP `422` explanation before cloning |

## Architecture

```text
  Git Repo History                     SQLite + JSON Artifacts
  [git log + cat-file]                 [data/gitrisk.db, data/models/]
          |                                         ^
          v                                         |
  backend/pipeline/                         backend/api/main.py (FastAPI)
    mine.py -> features.py -> train.py  -->   POST /analyze -> BackgroundTasks
          |                                   GET  /jobs/{id}
          v                                   GET  /repos/{id}/risk
  backend/pipeline/pr_risk.py                 POST /pr-risk (X-API-Key)
    diff base...head + jit + SHAP                   |
          |                                         v
          v                                 frontend/ (React + TypeScript)
  github-action/action.yml                    RepoForm -> JobProgress -> RiskTable + FileDetail
```

## Quickstart

### Backend (Local Python)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.api.main:app --reload
```

Interactive OpenAPI docs run at `http://127.0.0.1:8000/docs`.

### Frontend (React Dashboard)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` (matches the backend CORS allowlist).

### CLI (Pipeline & PR Scoring)

```bash
# Score a pull request diff between two commits and print Markdown
python -m backend.pipeline.pr_risk \
  --repo /path/to/repo \
  --base <base_sha> \
  --head <head_sha> \
  --model repo \
  --format markdown \
  --train-if-missing
```

### Docker (Backend API)

```bash
cp .env.example .env
# Edit .env and set GITRISK_API_KEY for POST /pr-risk
docker compose up --build
```

The API exposes port `8000` with persistent storage mounted at `./data:/app/data` and a `/health` container check.

> **Linux volume permissions:** The container runs as non-root `appuser` (UID/GID `1000:1000`). On Linux hosts, ensure the mounted volume is writable by either running `mkdir -p data && chown -R 1000:1000 data` or adding `user: "${UID}:${GID}"` under the `api` service in `docker-compose.yml`.

## GitHub Action Usage

Copy [github-action/example-workflow.yml](github-action/example-workflow.yml) into `.github/workflows/gitrisk.yml` on your target repository, keeping `gitrisk-ref` pinned to an immutable tag or 40-character commit SHA:

```yaml
uses: ./.gitrisk/github-action
with:
  base-sha: ${{ github.event.pull_request.base.sha }}
  head-sha: ${{ github.event.pull_request.head.sha }}
```

Ensure `fetch-depth: 0` is set so git history features are populated, keep the workflow gated to same-repository PRs (`head.repo.full_name == github.repository`), and keep `gitrisk-ref` pinned rather than tracking a mutable branch. The PR band scores the change as a whole; the file table shows how risky each touched file is on its own, so a small edit to a high-risk file can be a Low PR with a High file.

## Evaluation Method

Protocol and decision rules were written in [docs/EVALUATION.md](docs/EVALUATION.md) before each run; amendments are disclosed there (Amendment A1 was added after the first PR backtest and makes the ship rule stricter; the strict walk-forward run was added after the held-out version was underpowered). This repository's git history starts at Phase 10, so the order of writing cannot be verified from commit timestamps. Models are trained and evaluated chronologically on sliding cutoffs (`LOOKBACK = 180`, `WINDOW = 90`, `STEP = 90`) with future-window purging, paired cutoff resampling (`paired_bootstrap_diff`), and 30-day block bootstrapping for commit/PR evaluation.

Two automated sanity checks run alongside evaluation:

- **Label-permutation null check:** Shuffles training labels while scoring real test rows to check whether the classifier extracts signal above shuffled priors; it does **not** rule out confounding (such as file size) or prove cross-repo generalization.
- **Split-integrity check:** Randomly permutes all labels, train and test, and checks that mean test ROC-AUC stays near `0.50`; a pass shows no sign of train/test leakage in the split; it does **not** prove predictive value.

## Limitations

- **Seven hand-picked repositories, not a random sample:** Evaluation covers seven open-source Python repositories (`requests`, `rich`, `flask`, `click`, `jinja`, `httpx`, `scrapy`), so findings may not generalize to other ecosystems or private codebases.
- **File-level models tie a lines-of-code baseline:** Across evaluated repositories, tree and linear file models do not significantly outperform `nloc_only` under paired cutoff comparisons.
- **Python repositories only:** Complexity extraction (`lizard` + extension filters) and test-file detection target Python source files.
- **New files have no history:** Files introduced in a PR have no commit history before `base_sha` and are scored using `head_sha` complexity with zeroed churn/commit counts and recency sentinels.
- **Keyword labels are noisy:** Broad bug-fix labels rely on commit message patterns, and issue-linked strict labels sharply reduce positive counts in trailing test cutoffs.
- **PR backtest outcome measures same-file bug-fix persistence (hot spots):** The backtest checks whether a later bug-fix commit touches one of the same files within 90 days—not whether the scored change itself introduced a defect.
- **Percentile bands always flag a top 10%, and cut-offs/rules are heuristic:** Within-repo ranking always places the highest-scoring 10% of files in `High`, and both the `High` / `Medium` / `Low` thresholds and the `needs extra testing` trigger rule are heuristic rather than validated clinical thresholds.
- **In-process background jobs:** FastAPI `BackgroundTasks` runs jobs inside the API process, so queued or active jobs are lost on restart.
- **`POST /analyze` is unauthenticated and local only:** There is no user auth or rate limiting on repo analysis; bind and expose it locally only.
- **GitHub Action tested on one repository:** The GitHub Action has been exercised live on a fork of one repository (requests); it has not been tested on other repositories.
- **Heuristic tier is not empirically validated:** Short-history fallback rankings combine size, complexity, churn, commit-count, and prior-bugfix percentiles without an empirical combination study; no predictive claims are made for the combined score.
- **Constrained free demo server:** Public demo deployments (such as Render free tier) run on 0.1 CPU and 512 MB RAM and enforce strict timeouts, rate limits, and a 100 MB repository cap.

## Repo Layout

```text
GitRisk/
├── .github/workflows/ci.yml      # Backend pytest + results sync + frontend + docker CI checks
├── backend/
│   ├── api/                      # FastAPI app, SQLAlchemy models, schemas, background runner
│   ├── ml/                       # Walk-forward training, SHAP explain, pooled/strict eval, JIT backtest
│   └── pipeline/                 # Repo ingestion, git/lizard mining, feature builder, labeling, PR scorer
├── docs/
│   ├── CLAIMS.md                 # Auditable claims-to-JSON register (C1..C14)
│   ├── EVALUATION.md             # Evaluation protocol, amendments & change checklist
│   ├── RESULTS.md                # Full generated evaluation tables
│   └── results/*.json            # Schema-pinned machine-readable evaluation outputs
├── frontend/                     # Vite + React + TypeScript dashboard
├── github-action/                # Composite GitHub Action and pinned caller workflow example
├── scripts/                      # make_results.py & check_results.py doc sync scripts
├── tests/                        # Unit, API, leakage, and deterministic golden pipeline tests
├── Dockerfile
├── docker-compose.yml
├── LICENSE
└── requirements.txt
```

## License

MIT License — see [LICENSE](LICENSE).
