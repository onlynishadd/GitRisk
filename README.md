# CodeRisk AI

[![CI](https://github.com/your-org/coderisk-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/coderisk-ai/actions/workflows/ci.yml)

Leakage-free temporal defect risk scoring, SHAP explanations, and pull-request triage for Python repositories, backed by pre-registered evaluations showing where ML beats size baselines and where it ties.

> **TODO (Demo GIF):** Record and embed an end-to-end walkthrough GIF of repository submission, live stage polling, and interactive file inspection.

## What It Does

- **Mines repository history cleanly:** Extracts commit churn, author concentration, co-change coupling, and AST/complexity metrics (`lizard`) in a single-pass `git log` / blob-SHA SQLite cache pipeline without ever touching post-cutoff commits.
- **Trains per-repository models strictly in time order:** Evaluates XGBoost and linear baselines using sliding lookback/prediction windows with future-window purging so no future bug fix leaks into training.
- **Explains file rankings without raw probability illusions:** Ranks files by within-repository risk percentile (`high` / `medium` / `low`), paired with TreeSHAP feature contributions and complexity-flagged functions to review.
- **Triages pull requests via CLI, API, and GitHub Action:** Scores changed files and touched functions at `base...head` using the commit-level JIT scorer and posts idempotent PR summary comments.
- **Locks every empirical claim to tested JSON artifacts:** Synchronizes summary tables and claim links directly from reproducible evaluation runs via `scripts/make_results.py` and `scripts/check_results.py`.

## Screenshots

- **TODO (Dashboard Screenshot):** Capture the React dashboard showing the risk percentile table, level badges, SHAP reasons, and function breakdown panel.
- **TODO (PR Comment Screenshot):** Capture a live GitHub pull request comment posted by `github-action/example-workflow.yml` showing the PR triage table and verification footer.

## Results

> Generated automatically from `docs/results/*.json` by `python scripts/make_results.py` and verified by `python scripts/check_results.py`. Full tables are in [docs/RESULTS.md](docs/RESULTS.md) and claim audits are in [docs/CLAIMS.md](docs/CLAIMS.md).

<!-- RESULTS:START -->
_Schema v5 (`label_config_hash=e91849e8`) — all metrics rounded to 3 decimals._

### File-Level & Cross-Repo Defect Models

| Study / Model | Metric | Value (95% CI) | Comparison vs Baseline | Diff (95% CI) | Direction |
| --- | --- | --- | --- | --- | --- |
| `requests` (`xgboost_mono`) | ROC-AUC | 0.828 [0.776, 0.874] | `xgboost_mono vs nloc_only` | -0.005 [-0.033, +0.020] | **not significant** |
| `requests` (`xgboost_mono`) | ROC-AUC | 0.828 [0.776, 0.874] | `xgboost_mono vs random` | +0.413 [+0.328, +0.503] | **model better** |
| `rich` (`xgboost_mono`) | ROC-AUC | 0.792 [0.744, 0.847] | `xgboost_mono vs nloc_only` | -0.028 [-0.086, +0.035] | **not significant** |
| `rich` (`xgboost_mono`) | ROC-AUC | 0.792 [0.744, 0.847] | `xgboost_mono vs random` | +0.229 [+0.126, +0.325] | **model better** |
| `pooled` (`per_repo_xgboost_small`) | Macro ROC-AUC | 0.729 | `per_repo_xgboost_small vs random` | +0.291 [+0.219, +0.362] | **model better** |
| `pooled` (`per_repo_xgboost_small`) | Macro ROC-AUC | 0.729 | `per_repo_xgboost_small vs nloc_only` | -0.017 [-0.050, +0.014] | **not significant** |
| `pooled` (`pooled_xgboost`) | Macro ROC-AUC | 0.696 | `pooled xgboost vs nloc_only` | -0.040 [-0.079, +0.010] | **not significant** |
| `pooled` (`pooled_logistic`) | Macro ROC-AUC | 0.716 | `pooled logistic vs nloc_only` | -0.029 [-0.058, -0.001] | **model worse** |
| `pooled` (`pooled_xgboost`) | Macro ROC-AUC | 0.696 | `pooled xgboost vs per-repo xgboost` | +0.030 [-0.028, +0.085] | **not significant** |
| `strict` (10B tail, ok=0) | ROC-AUC | nan (insufficient) | `xgboost_small vs nloc_only` | nan | **not significant** |
| `strict_walkforward` (10B-2 Cond A) | Macro ROC-AUC | 0.674 [0.624, 0.726] | `xgboost_small vs nloc_only` | -0.089 [-0.129, -0.050] | **model worse** |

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
| `author_experience` | +0.259 | [+0.214, +0.298] | **model better** |
| `churn_touched_files_90d` | -0.006 | [-0.039, +0.027] | **not significant** |

> Note: `author_experience` alone scores below chance (ROC-AUC `0.462 [0.429, 0.497]`, opposite to the classic direction), so wins against it are not counted as model value.

### Dataset Mining Throughput (7 Repositories)

- **Warm cached rebuild time:** mean `1.466 s` | max `2.469 s` | total `10.265 s` across `22522` rows.
<!-- RESULTS:END -->

## What We Learned

- **The file-level model ties a lines-of-code baseline:** Per-repo defect models easily beat random ranking, yet across paired cutoff comparisons their discrimination is statistically indistinguishable from ranking files by source lines alone ([per-repo claim](docs/CLAIMS.md#L9), [single-repo claim](docs/CLAIMS.md#L15)).
- **A pooled cross-repo model does not transfer:** Training a single classifier across multiple repositories fails to improve over lines of code on unseen repositories, because repository size distributions and commit conventions differ sharply ([cross-repo claim](docs/CLAIMS.md#L10)).
- **Cleaner issue-linked labels did not help the model:** Restricting targets to commits with explicit issue-closing links left the held-out tails too sparse to evaluate under the pre-registered holdout gate, and exploratory walk-forward evaluation showed the tree model underperforming raw file size ([held-out strict claim](docs/CLAIMS.md#L13), [exploratory strict claim](docs/CLAIMS.md#L14)).
- **The PR scorer is partially validated, and High-level PRs are followed by same-file fixes about twice as often as Low-level ones, with heuristic cut-offs:** The commit-level JIT scorer beats line-count, file-count, and max-complexity commit baselines while tying max file size, prior file bug fixes, and recent touched-file churn; its percentile-band labels remain heuristic triage cut-offs ([PR status claim](docs/CLAIMS.md#L16), [High/Low ratio claim](docs/CLAIMS.md#L17), [heuristic cut-offs claim](docs/CLAIMS.md#L18)).

## Architecture

```text
  Git Repo History                     SQLite + JSON Artifacts
  [git log + cat-file]                 [data/coderisk.db, data/models/]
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
# Edit .env and set CODERISK_API_KEY for POST /pr-risk
docker compose up --build
```

The API exposes port `8000` with persistent storage mounted at `./data:/app/data` and a `/health` container check.

> **Linux volume permissions:** The container runs as non-root `appuser` (UID/GID `1000:1000`). On Linux hosts, ensure the mounted volume is writable by either running `mkdir -p data && chown -R 1000:1000 data` or adding `user: "${UID}:${GID}"` under the `api` service in `docker-compose.yml`.

## GitHub Action Usage

Copy [github-action/example-workflow.yml](github-action/example-workflow.yml) into `.github/workflows/coderisk.yml` on your target repository, replacing `your-org/coderisk-ai` with your fork/repo and pinning `coderisk-ref` to an immutable tag or 40-character commit SHA:

```yaml
uses: ./.coderisk/github-action
with:
  base-sha: ${{ github.event.pull_request.base.sha }}
  head-sha: ${{ github.event.pull_request.head.sha }}
```

Ensure `fetch-depth: 0` is set so git history features are populated, keep the workflow gated to same-repository PRs (`head.repo.full_name == github.repository`), and leave the pinned `coderisk-ref` input in place rather than tracking a mutable branch.

## Evaluation Method

All metrics, bootstrap intervals, and decision rules are pre-registered in [docs/EVALUATION.md](docs/EVALUATION.md). Models are trained and evaluated chronologically on sliding cutoffs (`LOOKBACK = 180`, `WINDOW = 90`, `STEP = 90`) with future-window purging, paired cutoff resampling (`paired_bootstrap_diff`), and 30-day block bootstrapping for commit/PR evaluation.

Two automated sanity checks run alongside evaluation:

- **Label-permutation null check:** Shuffles training labels while scoring real test rows to check whether the classifier extracts signal above shuffled priors; it does **not** rule out confounding (such as file size) or prove cross-repo generalization.
- **Split-integrity check:** Replaces both train and test labels with independent random `0/1` draws and verifies mean test ROC-AUC stays near `0.50`, proving the split harness contains no target leakage or train/test row duplication; it does **not** prove predictive value or label accuracy.

## Limitations

- **Python repositories only:** Complexity extraction (`lizard` + extension filters) and test-file detection target Python source files.
- **New files have no history:** Files introduced in a PR have no commit history before `base_sha` and are scored using `head_sha` complexity with zeroed churn/commit counts and recency sentinels.
- **Keyword labels are noisy:** Broad bug-fix labels rely on commit message patterns, and issue-linked strict labels sharply reduce positive counts in trailing test cutoffs.
- **Outcome definition:** PR backtest labels record whether a later bug-fix commit touched one of the same files within 90 days—not a causal proof that the scored change itself introduced a defect.
- **In-process background jobs:** FastAPI `BackgroundTasks` runs jobs inside the API process, so queued or active jobs are lost on restart.
- **`POST /analyze` is unauthenticated and local only:** There is no user auth or rate limiting on repo analysis; bind and expose it locally only.
- **GitHub Action live status:** Workflow YAML and composite action execution are verified through local CLI/unit tests and remain untested live on GitHub Actions until executed in a repository workflow run.

## Repo Layout

```text
coderisk-ai/
├── .github/workflows/ci.yml      # Backend pytest + results sync + frontend CI checks
├── backend/
│   ├── api/                      # FastAPI app, SQLAlchemy models, schemas, background runner
│   ├── ml/                       # Walk-forward training, SHAP explain, pooled/strict eval, JIT backtest
│   └── pipeline/                 # Repo ingestion, git/lizard mining, feature builder, labeling, PR scorer
├── docs/
│   ├── CLAIMS.md                 # Auditable claims-to-JSON register
│   ├── EVALUATION.md             # Pre-registered protocol & change checklist
│   ├── RESULTS.md                # Full generated evaluation tables
│   └── results/*.json            # Schema-pinned machine-readable evaluation outputs
├── frontend/                     # Vite + React + TypeScript dashboard
├── github-action/                # Composite GitHub Action and pinned caller workflow example
├── scripts/                      # make_results.py & check_results.py doc sync scripts
├── tests/                        # Unit, API, leakage, and deterministic golden pipeline tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
